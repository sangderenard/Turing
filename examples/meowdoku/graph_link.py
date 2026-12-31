"""Put a run on the shared Meowdoku graph: a graph-only Nodus link armed for the caller.

``POST /api/nodus/graph-link`` with ``{"op": "arm" | "renew" | "disarm" | "list", "label": ..., "link_id": ...}``.

Only server-side receipts choose the link. The owner comes from the request's
session. The link name is ``run-<digest of the owner>-<ordinal>``. The tickets
come from ``link_tickets``. nodus-messenger's authenticated console hosts the
listener on a free port with its front route, adds the graph reader with the
run's label, and admits exactly these tickets (``play_arm``, which arms any
leased link name; nodus ``include/nodus_link_rows.h``). The caller's own Nodus
instance then sends the answer's ``dial`` action to its own console
(``link_dial``), then ``graph_share`` on the same id, and asks ``renew`` here
before ``expires_at``. No key file is made per run, and
the link carries graph readings only.

Who may arm is decided once, in ``owner``. A signed-in account always may.
A guest player (the ``meowdoku_player`` identity) and a preview account may
only while the server runs with ``--graph-link-guests``.
"""
from contextlib import closing
import hashlib
import json
import re
import sqlite3
import threading
import time
import weakref

from meowdoku import link_tickets, nodus_service, play_identity


PATH = "/api/nodus/graph-link"
INSTANCE = "nodus-messenger"
DATABASE = "graph_links.sqlite"
MOST_PER_OWNER = 4          # live runs one owner may hold at once
LABEL = re.compile(r"[^\x00-\x1f\x7f]{1,80}")


# One threaded server owns this registry. Keep a lock alive while any caller
# holds or waits for it, without retaining an entry for every past guest.
_owner_locks = weakref.WeakValueDictionary()
_locks_guard = threading.Lock()


def _owner_lock(who):
    with _locks_guard:
        lock = _owner_locks.get(who)
        if lock is None:
            lock = _owner_locks[who] = threading.Lock()
        return lock


class Refused(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


def owner(handler, sessions):
    """The one authorization check: who is asking, or None when nobody may arm."""
    principal = handler._principal()
    if principal.user_id is not None and principal.role not in ("guest", "trial"):
        return f"account:{principal.user_id}"
    if not getattr(sessions, "graph_link_guests", False):
        return None
    if principal.user_id is not None and principal.role == "trial":
        return f"account:{principal.user_id}"
    subject = play_identity.subject_for_cookie(handler.headers, sessions.accounts_db)
    return f"player:{subject}" if subject else None


def _request(handler):
    headers = handler.headers
    expected = ("https://" if handler._is_secure() else "http://") + (headers.get("Host") or "")
    if headers.get("Origin") not in (None, expected) or headers.get("Sec-Fetch-Site") == "cross-site":
        raise Refused(403, "Same-origin request required")
    lengths = headers.get_all("Content-Length", [])
    if (headers.get_content_type() != "application/json" or "Transfer-Encoding" in headers
            or len(lengths) != 1 or not re.fullmatch(r"[1-9][0-9]{0,3}", lengths[0]) or int(lengths[0]) > 2048):
        raise Refused(400, "Expected a bounded JSON request")
    try:
        body = json.loads(handler.rfile.read(int(lengths[0])))
    except (ValueError, RecursionError):
        raise Refused(400, "Invalid graph link request") from None
    if not isinstance(body, dict) or body.get("op") not in ("arm", "renew", "disarm", "list"):
        raise Refused(400, "Expected op arm, renew, disarm or list")
    fields = {"list": {"op"}, "arm": {"op", "label"}}.get(body["op"], {"op", "label", "link_id"})
    if set(body) != fields:
        raise Refused(400, f"{body['op']} takes " + ", ".join(sorted(fields)))
    if "label" in body and (not isinstance(body["label"], str) or not LABEL.fullmatch(body["label"])):
        raise Refused(400, "A label is one line of 1 to 80 characters")
    if "link_id" in body and (not isinstance(body["link_id"], str) or not re.fullmatch(r"[0-9a-f]{32}", body["link_id"])):
        raise Refused(400, "Invalid link identifier")
    return body


def _open(sessions):
    db = sqlite3.connect(sessions.state.sql_dir / DATABASE, timeout=5, isolation_level=None)
    db.execute("CREATE TABLE IF NOT EXISTS runs (owner TEXT NOT NULL, label TEXT NOT NULL, ordinal INTEGER NOT NULL, "
               "link_id TEXT NOT NULL, expires_at INTEGER NOT NULL, PRIMARY KEY (owner, label), UNIQUE (owner, ordinal))")
    return db


def name(who, ordinal):
    return "run-" + hashlib.sha256(who.encode()).hexdigest()[:32] + "-" + str(ordinal)


def account(who, label, ordinal):
    # An opaque native transport identity bound to this owner and run. No account privilege is derived.
    scope = json.dumps([who, label, ordinal], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(scope).digest()[:8], "little") or 1


def _slot(db, who, label, now):
    """This run's ordinal: the one it holds, else the lowest free one. Expired runs give theirs back."""
    db.execute("DELETE FROM runs WHERE owner = ? AND expires_at <= ?", (who, now))
    row = db.execute("SELECT ordinal FROM runs WHERE owner = ? AND label = ?", (who, label)).fetchone()
    if row:
        return row[0]
    taken = {r[0] for r in db.execute("SELECT ordinal FROM runs WHERE owner = ?", (who,))}
    if len(taken) >= MOST_PER_OWNER:
        raise Refused(429, f"At most {MOST_PER_OWNER} runs on the shared graph at once")
    return min(set(range(MOST_PER_OWNER)) - taken)


def _console(handler, sessions, action):
    with closing(handler._nodus_db()) as nodus_db:
        action["expected_revision"] = nodus_service.digest(nodus_db, sessions.state, INSTANCE)["revision"]
        receipt = nodus_service.ui_action(nodus_db, sessions.state, INSTANCE, action)
    link = receipt.get("link")
    if receipt.get("handled") is not True or not isinstance(link, dict):
        raise Refused(503, "The shared graph's link is unavailable")
    return link


def _endpoint(handler, path):
    """Where the caller's instance dials: this public origin's front route for the run."""
    host = (handler.headers.get("Host") or "").strip()
    hostname, _, port = host.rpartition(":") if host.count(":") == 1 else (host, "", "")
    secure = handler._is_secure()
    return {"host": hostname or host, "port": int(port) if port.isdigit() else (443 if secure else 80),
            "secure": secure, "path": path}


def _admit(handler, sessions, body):
    who = owner(handler, sessions)
    if who is None:
        raise Refused(403, "A signed-in account is required")
    # Include the console round trip without holding a SQLite write transaction.
    with _owner_lock(who), closing(_open(sessions)) as db:
        now = int(time.time())
        if body["op"] == "list":
            db.execute("DELETE FROM runs WHERE owner = ? AND expires_at <= ?", (who, now))
            rows = db.execute("SELECT label, ordinal, link_id, expires_at FROM runs WHERE owner = ? ORDER BY ordinal", (who,))
            return {"runs": [{"label": label, "name": name(who, ordinal), "link_id": link_id, "expires_at": expires}
                             for label, ordinal, link_id, expires in rows]}
        label = body["label"]
        if body["op"] == "arm":
            ordinal = _slot(db, who, label, now)
            prefix = name(who, ordinal)
            tickets = link_tickets.issue(link_tickets.load_key(sessions.state.secrets_dir), prefix,
                                         account(who, label, ordinal))
            link = _console(handler, sessions, {
                "op": "play_arm", "id": prefix, "link_id": tickets["link_id"], "account": str(tickets["account"]),
                "key_file": str(sessions.state.secrets_dir / link_tickets.KEY_FILE),
                "expires_at": tickets["expires_at"], "renew": False, "name": label})
            if link.get("state") != "waiting":
                raise Refused(503, "The shared graph's link is unavailable")
            db.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?) "
                       "ON CONFLICT(owner, label) DO UPDATE SET ordinal = excluded.ordinal, "
                       "link_id = excluded.link_id, expires_at = excluded.expires_at",
                       (who, label, ordinal, tickets["link_id"], tickets["expires_at"]))
            tickets["account"] = str(tickets["account"])        # exact uint64 across JSON and JavaScript
            endpoint = _endpoint(handler, tickets["path"])
            # The action the caller's own instance sends to its console as it stands (add expected_revision), then
            # graph_share on the same id. nodus tools/native_console.h link_dial.
            dial = {"op": "link_dial", "id": prefix, "host": endpoint["host"], "port": endpoint["port"], "prefix": prefix,
                    "secure": endpoint["secure"], "control_ticket": tickets["control_ticket"],
                    "bulk_ticket": tickets["bulk_ticket"]}
            return {"name": prefix, "tickets": tickets, "endpoint": endpoint, "dial": dial}
        row = db.execute("SELECT ordinal, link_id FROM runs WHERE owner = ? AND label = ? AND expires_at > ?",
                         (who, label, now)).fetchone()
        if row is None or row[1] != body["link_id"]:
            raise Refused(404, "No such run on the shared graph")
        prefix = name(who, row[0])
        if body["op"] == "disarm":
            _console(handler, sessions, {"op": "play_disarm", "id": prefix, "link_id": row[1]})
            deleted = db.execute("DELETE FROM runs WHERE owner = ? AND label = ? AND link_id = ?",
                                 (who, label, row[1]))
            if deleted.rowcount != 1:
                raise Refused(409, "The run changed; list runs again")
            return {"released": True, "name": prefix}
        expires = now + link_tickets.DEFAULT_LIFE
        link = _console(handler, sessions, {
            "op": "play_arm", "id": prefix, "link_id": row[1], "account": str(account(who, label, row[0])),
            "key_file": str(sessions.state.secrets_dir / link_tickets.KEY_FILE), "expires_at": expires, "renew": True})
        if link.get("state") != "linked":
            raise Refused(409, "The run is not linked; arm it again")
        updated = db.execute("UPDATE runs SET expires_at = ? WHERE owner = ? AND label = ? AND link_id = ?",
                             (expires, who, label, row[1]))
        if updated.rowcount != 1:
            raise Refused(409, "The run changed; list runs again")
        return {"linked": True, "name": prefix, "link_id": row[1], "expires_at": expires}


def route(handler, sessions):
    handler.close_connection = True
    direct_loopback = not handler._via_proxy and handler.client_address[0] in ("127.0.0.1", "::1")
    if not (handler._is_secure() or direct_loopback):
        return handler._json({"error": "HTTPS required"}, 403)
    try:
        result = _admit(handler, sessions, _request(handler))
    except Refused as error:
        return handler._json({"error": str(error)}, error.status)
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, RecursionError,
            link_tickets.LinkKeyMissing, nodus_service.NodusError):
        # A missing key, an old console or an uncertain action never discloses a path or a ticket.
        return handler._json({"error": "The shared graph's link is unavailable"}, 503)
    return handler._json(result)
