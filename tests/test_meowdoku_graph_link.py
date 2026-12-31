"""A run on the shared graph: who may arm, the run's name, its slot and the exact native actions."""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from email.message import Message
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from threading import Event

import pytest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples"), str(ROOT / "tests")]
from test_meowdoku_play_identity import _web, portal, tls  # noqa: E402,F401
from meowdoku import graph_link, link_tickets  # noqa: E402

# nodus include/nodus_link_rows.h run_link_name: run-<32 lowercase hex>-<ordinal, no leading zero>
RUN = re.compile(r"run-[0-9a-f]{32}-(0|[1-9][0-9]{0,9})")


class Handler:
    def __init__(self, body, *, role="member", user_id=7, origin=None, cookie=None):
        self.headers = Message()
        raw = json.dumps(body).encode()
        self.headers["Host"] = "home.example:8766"
        self.headers["Content-Type"] = "application/json"
        self.headers["Content-Length"] = str(len(raw))
        if origin:
            self.headers["Origin"] = origin
        if cookie:
            self.headers["Cookie"] = cookie
        self.rfile = io.BytesIO(raw)
        self.principal = SimpleNamespace(role=role, user_id=user_id)
        self.answer = None
        self._via_proxy = False
        self.client_address = ("127.0.0.1", 5000)

    def _principal(self):
        return self.principal

    def _is_secure(self):
        return True

    def _json(self, doc, status=200):
        self.answer = (status, doc)


def _sessions(tmp_path, guests=False):
    link_tickets.create_key(tmp_path)
    state = SimpleNamespace(sql_dir=tmp_path, secrets_dir=tmp_path)
    return SimpleNamespace(state=state, graph_link_guests=guests, accounts_db=None)


def _console(monkeypatch, states):
    sent = []

    def console(handler, sessions, action):
        sent.append(dict(action))
        return {"state": states.pop(0), "listen_port": 50123}
    monkeypatch.setattr(graph_link, "_console", console)
    return sent


def _post(sessions, body, **handler):
    h = Handler(body, **handler)
    graph_link.route(h, sessions)
    return h.answer


def test_arm_renew_list_disarm_send_the_exact_native_actions(tmp_path, monkeypatch):
    sessions = _sessions(tmp_path)
    sent = _console(monkeypatch, ["waiting", "linked", "linked"])
    status, armed = _post(sessions, {"op": "arm", "label": "YoungMan dual IR"})
    assert status == 200 and RUN.fullmatch(armed["name"])
    assert armed["name"] == "run-" + hashlib.sha256(b"account:7").hexdigest()[:32] + "-0"
    tickets = armed["tickets"]
    assert armed["endpoint"] == {"host": "home.example", "port": 8766, "secure": True, "path": f"/ws/link/{armed['name']}/"}
    arm = sent[0]
    assert arm == {"op": "play_arm", "id": armed["name"], "link_id": tickets["link_id"], "account": tickets["account"],
                   "key_file": str(tmp_path / link_tickets.KEY_FILE), "expires_at": tickets["expires_at"],
                   "renew": False, "name": "YoungMan dual IR"}
    assert arm["key_file"] not in json.dumps(armed)
    assert armed["dial"] == {"op": "link_dial", "id": armed["name"], "host": "home.example", "port": 8766,
                             "prefix": armed["name"], "secure": True, "control_ticket": tickets["control_ticket"],
                             "bulk_ticket": tickets["bulk_ticket"]}
    for name, channel in (("control", link_tickets.CONTROL), ("bulk", link_tickets.BULK)):
        ticket = base64.b64decode(tickets[name + "_ticket"], validate=True)
        assert ticket == link_tickets.sign(link_tickets.load_key(tmp_path), channel, link_tickets.DIALER,
                                           bytes.fromhex(tickets["link_id"]), armed["name"], int(tickets["account"]),
                                           tickets["issued_at"], tickets["expires_at"], ticket[80:96])
    held = {"label": "YoungMan dual IR", "link_id": tickets["link_id"]}
    status, renewed = _post(sessions, {"op": "renew", **held})
    assert status == 200 and renewed["linked"] and sent[1]["renew"] is True and sent[1]["id"] == armed["name"]
    assert sent[1]["account"] == arm["account"] and "name" not in sent[1]
    status, listed = _post(sessions, {"op": "list"})
    assert [run["name"] for run in listed["runs"]] == [armed["name"]]
    status, released = _post(sessions, {"op": "disarm", **held})
    assert status == 200 and released["released"]
    assert sent[2] == {"op": "play_disarm", "id": armed["name"], "link_id": tickets["link_id"]}
    assert _post(sessions, {"op": "list"})[1] == {"runs": []}


def test_each_owner_gets_its_own_names_and_a_bounded_number_of_slots(tmp_path, monkeypatch):
    sessions = _sessions(tmp_path)
    _console(monkeypatch, ["waiting"] * 10)
    names = [_post(sessions, {"op": "arm", "label": f"run {i}"})[1]["name"] for i in range(graph_link.MOST_PER_OWNER)]
    assert [n.rsplit("-", 1)[1] for n in names] == [str(i) for i in range(graph_link.MOST_PER_OWNER)]
    assert _post(sessions, {"op": "arm", "label": "one too many"})[0] == 429
    assert _post(sessions, {"op": "arm", "label": "run 0"})[1]["name"] == names[0]      # the same run keeps its slot
    other = _post(sessions, {"op": "arm", "label": "run 0"}, user_id=8)[1]["name"]
    assert RUN.fullmatch(other) and other.split("-")[1] != names[0].split("-")[1]


def test_guests_need_the_server_flag_and_requests_are_exact(tmp_path, monkeypatch):
    sent = _console(monkeypatch, ["waiting"] * 4)
    plain = _sessions(tmp_path)
    assert _post(plain, {"op": "arm", "label": "x"}, role="guest", user_id=None)[0] == 403
    assert _post(plain, {"op": "arm", "label": "x"}, role="trial", user_id=9)[0] == 403
    flagged = SimpleNamespace(**{**vars(plain), "graph_link_guests": True})
    assert _post(flagged, {"op": "arm", "label": "x"}, role="trial", user_id=9)[0] == 200
    # A guest without a player identity has nobody to bind the run to.
    monkeypatch.setattr(graph_link.play_identity, "subject_for_cookie", lambda headers, db: None)
    assert _post(flagged, {"op": "arm", "label": "x"}, role="guest", user_id=None)[0] == 403
    monkeypatch.setattr(graph_link.play_identity, "subject_for_cookie", lambda headers, db: "subject-1")
    status, armed = _post(flagged, {"op": "arm", "label": "x"}, role="guest", user_id=None)
    assert status == 200 and armed["name"] == "run-" + hashlib.sha256(b"player:subject-1").hexdigest()[:32] + "-0"
    count = len(sent)
    for body in ({"op": "arm"}, {"op": "arm", "label": ""}, {"op": "arm", "label": "a\nb"}, {"op": "arm", "label": "x" * 81},
                 {"op": "arm", "label": "x", "name": "run-0"}, {"op": "arm", "label": "x", "key_file": "k"},
                 {"op": "renew", "label": "x"}, {"op": "renew", "label": "x", "link_id": "XYZ"}, {"op": "play_arm"}, []):
        assert _post(plain, body)[0] == 400
    assert _post(plain, {"op": "arm", "label": "x"}, origin="https://elsewhere.invalid")[0] == 403
    assert _post(plain, {"op": "renew", "label": "never armed", "link_id": "1" * 32})[0] == 404
    assert len(sent) == count


def test_unflagged_guest_is_refused_by_the_running_portal(tmp_path, tls):
    with portal(_web(tmp_path), tls) as (sessions, request):
        guest = request("POST")[2].split(";", 1)[0]
        status, doc, _ = request("POST", guest, headers={"Content-Type": "application/json"},
                                 body=json.dumps({"op": "arm", "label": "x"}), path=graph_link.PATH)
        assert status == 403 and set(doc) == {"error"}


@pytest.mark.parametrize("release", [False, True])
def test_overlapping_arms_and_replacement(tmp_path, monkeypatch, release):
    sessions = _sessions(tmp_path)
    first = {"op": "arm", "label": "one"}
    second = {"op": "arm", "label": "two"}
    if release:
        _console(monkeypatch, ["waiting"])
        _, armed = _post(sessions, first)
        second = first
        first = {"op": "disarm", "label": "one", "link_id": armed["tickets"]["link_id"]}

    paused, resume, started, overtook = Event(), Event(), Event(), Event()

    def console(handler, sessions, action):
        if paused.is_set():
            overtook.set()
        else:
            paused.set()
            assert resume.wait(5)
        return {"state": "waiting"}

    def competing_arm():
        started.set()
        return _post(sessions, second)

    monkeypatch.setattr(graph_link, "_console", console)
    with ThreadPoolExecutor(max_workers=2) as pool:
        earlier = pool.submit(_post, sessions, first)
        try:
            assert paused.wait(5)
            later = pool.submit(competing_arm)
            assert started.wait(5)
            assert not overtook.wait(0.25)
        finally:
            resume.set()
        assert earlier.result()[0] == 200
        status, replacement = later.result()
        assert status == 200
    runs = _post(sessions, {"op": "list"})[1]["runs"]
    assert [run["label"] for run in runs] == (["one"] if release else ["one", "two"])
    assert len({run["name"] for run in runs}) == len(runs)
    assert runs[-1]["link_id"] == replacement["tickets"]["link_id"]


@pytest.mark.parametrize("op", ["disarm", "renew"])
def test_changed_receipt_during_console_call(tmp_path, monkeypatch, op):
    sessions = _sessions(tmp_path)
    _console(monkeypatch, ["waiting"])
    _, armed = _post(sessions, {"op": "arm", "label": "one"})
    old = armed["tickets"]["link_id"]
    new = "0" * 32 if old != "0" * 32 else "1" * 32

    def replace(handler, sessions, action):
        with closing(graph_link._open(sessions)) as other:
            other.execute("UPDATE runs SET link_id = ?, expires_at = ? WHERE link_id = ?", (new, 4102444800, old))
        return {"state": "linked"}

    monkeypatch.setattr(graph_link, "_console", replace)
    assert _post(sessions, {"op": op, "label": "one", "link_id": old})[0] == 409
    run, = _post(sessions, {"op": "list"})[1]["runs"]
    assert (run["link_id"], run["expires_at"]) == (new, 4102444800)
