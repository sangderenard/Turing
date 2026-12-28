"""Drive one request through meowdoku's real HTTP handler and name the code that answered it.

``DispatchProbe`` starts ``server.make_handler`` on a loopback ThreadingHTTPServer over a throwaway web folder, with one
fixture account holding the admin role (case 8a42e65c, ticket 6984667b).  ``probe.request(method, path)`` signs each request
in with a fresh session (so a catalog entry such as the logout cannot sign the next one out) and returns the status, the
body and ``calls``: every function defined under the meowdoku package (or speaktome_api, which the server imports for its
catalog routes) that ran while the request was served, as ``module:qualname``.

A test asserts that the handler it expects is in ``calls``.  That is stronger than "not 404": a route may fall through to
a generic answer, and a handler's own refusal (a missing header, HTTPS required, an unknown id) still proves dispatch.

Requests are served one at a time; the profile hook is installed only on the server's request threads and removed on exit.
"""
from __future__ import annotations

import http.client
import json
import pathlib
import shutil
import sys
import tempfile
import threading
import warnings
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

from meowdoku import lifecycle, server, service_jobs  # noqa: E402

MEOWDOKU = str(pathlib.Path(server.__file__).resolve().parent)
ROOTS = (MEOWDOKU,)
MODULE_MARKS = ("speaktome_api",)


@dataclass
class Result:
    status: int | str
    body: bytes
    calls: tuple = field(default_factory=tuple)
    headers: dict = field(default_factory=dict)

    def json(self):
        return json.loads(self.body)

    def called(self, name: str) -> bool:
        """True when a recorded call is ``name`` or ends with it (``Handler._whoami``, ``routes:index_route``)."""
        return any(call == name or call.endswith(":" + name) or call.endswith("." + name) for call in self.calls)


def _label(code) -> str:
    return pathlib.Path(code.co_filename).stem + ":" + code.co_qualname


class DispatchProbe:
    """Context manager: ``with DispatchProbe() as probe: probe.request("GET", "/api/whoami")``."""

    def __init__(self, role: str = "admin", username: str = "probeadmin", timeout: float = 10.0):
        self.role, self.username, self.timeout = role, username, timeout
        self._calls: list[str] = []
        self._done = threading.Event()
        self._recording = threading.local()
        self.left_behind: list[str] = []                 # paths __exit__ could not remove (a locked DLL on Windows)

    # ---- the profile hook: only frames of request threads, only code under the roots
    def _profile(self, frame, event, arg):
        if event != "call" or not getattr(self._recording, "on", False):
            return
        code = frame.f_code
        name = code.co_filename
        if name.startswith(ROOTS) or any(mark in name for mark in MODULE_MARKS):
            self._calls.append(_label(code))

    def __enter__(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="dispatch-probe-", ignore_cleanup_errors=True)
        web = pathlib.Path(self._tmp.name) / "web"
        web.mkdir()
        (web / "boards.json").write_text('{"boards":[],"levels":{}}')
        # main() wires these after Sessions(...); without them /api/profile, /api/lifecycle and /api/radio/jukebox crash
        self.sessions = server.Sessions(web, server.Profiles(pathlib.Path(self._tmp.name) / "profiles.json"))
        self.sessions.jobs = service_jobs.Registry(self.sessions.accounts_db, self.sessions.instance)
        accounts = self.sessions.accounts
        self.user_id = accounts.signup(self.username, "probe-password-" + self.username)["id"]
        if self.role != "member":
            with accounts.lock:
                db = accounts._conn
                db.execute("CREATE TABLE IF NOT EXISTS account_roles"
                           "(user_id INTEGER PRIMARY KEY, role TEXT, granted_by TEXT, created_at REAL)")
                db.execute("INSERT OR REPLACE INTO account_roles VALUES (?, ?, 'dispatch-probe', 0)", (self.user_id, self.role))
                db.commit()
        probe = self
        base = server.make_handler(self.sessions)

        class Handler(base):
            def handle(self):
                probe._recording.on = True
                try:
                    super().handle()
                finally:
                    probe._recording.on = False
                    probe._done.set()

        Handler.__name__ = base.__name__
        Handler.__qualname__ = base.__qualname__
        self._previous_profile = threading.getprofile() if hasattr(threading, "getprofile") else None
        threading.setprofile(self._profile)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        port = self.httpd.server_port
        self.sessions.lifecycle = lifecycle.Lifecycle(self.sessions, self.sessions.state, port,
                                                      lambda: server.Table(web, self.sessions.profiles))
        self.sessions.lifecycle.server = self.httpd
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        threading.setprofile(self._previous_profile)
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5)
        self.sessions.accounts._conn.close()            # Windows: an open sqlite file cannot be removed
        self._cleanup()
        return False

    def _cleanup(self):
        """Remove the temp dir; what Windows keeps locked is left behind and named, not raised (ticket 6edc3d12).

        A palette_rank request makes the server load a palette scorer DLL from inside the temp dir, and Windows will not
        unlink a loaded DLL.  On Python 3.11 ``ignore_cleanup_errors=True`` does not cover every route: TemporaryDirectory's
        onerror calls ``_resetperms`` (chmod) outside its own PermissionError guard, so the error can escape and fail the
        module teardown of a run whose tests all passed (seen once in a 378-test catalog dispatch run).
        """
        try:
            self._tmp.cleanup()
        except OSError as error:
            shutil.rmtree(self._tmp.name, ignore_errors=True)
            root = pathlib.Path(self._tmp.name)
            self.left_behind = sorted(str(p) for p in root.rglob("*")) or ([str(root)] if root.exists() else [])
            warnings.warn("dispatch probe left %d path(s) in %s: %s" % (len(self.left_behind), root, error),
                          RuntimeWarning, stacklevel=3)

    def request(self, method: str, path: str, body: bytes | str | dict | None = None, headers: dict | None = None,
                signed_in: bool = True, https: bool = False) -> Result:
        """One request on its own connection.  ``https`` adds the loopback proxy's X-Forwarded headers (proxy_trust)."""
        if isinstance(body, dict):
            body = json.dumps(body)
        if body is None and method not in ("GET", "HEAD", "DELETE"):
            body = "{}"
        sent = {"Content-Type": "application/json", "Connection": "close"}
        if signed_in:
            sent["Cookie"] = server.ACCOUNT_COOKIE + "=" + self.sessions.accounts.create_session(self.user_id)
        if https:
            sent.update({"X-Forwarded-For": "127.0.0.1", "X-Forwarded-Proto": "https"})
        sent.update(headers or {})
        self._calls = []
        self._done.clear()
        connection = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=self.timeout)
        try:
            connection.request(method, path, body=body, headers=sent)
            response = connection.getresponse()
            raw, status = response.read(), response.status
            received = dict(response.getheaders())
        except (OSError, http.client.HTTPException) as error:
            raw, status, received = b"", type(error).__name__, {}
        finally:
            connection.close()
        self._done.wait(self.timeout)
        return Result(status, raw, tuple(self._calls), received)
