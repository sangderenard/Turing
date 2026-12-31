"""Browser admission boundaries at the existing HTTPS portal."""
import base64
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples"), str(ROOT / "tests")]
from test_meowdoku_play_identity import _web, portal, tls  # noqa: E402,F401
from meowdoku import link_tickets, play_link  # noqa: E402


def test_both_authentic_tickets_match_exact_native_action_and_lease(tmp_path):
    link_tickets.create_key(tmp_path)
    seat = {"graph": "served-17984691746270714/live page", "identity": "web-live-" + "a" * 32,
            "actor_slot": 7, "session": "9007199254740993"}
    body = {"graph": seat["graph"], "session": seat["session"]}
    arm, pair = play_link._prepare(seat, body, tmp_path)
    assert arm["op"] == "play_arm" and arm["renew"] is False
    assert arm["id"] == "play-" + hashlib.sha256(body["graph"].encode()).hexdigest()[:32] + "-7"
    assert pair["path"] == f"/ws/link/{arm['id']}/"
    assert pair["link_id"] == arm["link_id"] and pair["account"] == arm["account"]
    assert pair["expires_at"] == arm["expires_at"] == pair["issued_at"] + link_tickets.DEFAULT_LIFE
    assert arm["key_file"] not in json.dumps(pair)
    for name, channel in (("control", link_tickets.CONTROL), ("bulk", link_tickets.BULK)):
        ticket = base64.b64decode(pair[name + "_ticket"], validate=True)
        assert len(ticket) == 128
        assert ticket == link_tickets.sign(link_tickets.load_key(tmp_path), channel, link_tickets.DIALER,
                                           bytes.fromhex(arm["link_id"]), arm["id"], int(arm["account"]),
                                           pair["issued_at"], pair["expires_at"], ticket[80:96])
    held = dict(body, link_id=pair["link_id"])
    renew, fresh = play_link._prepare(seat, held, tmp_path)
    assert fresh is None and renew["renew"] and renew["link_id"] == arm["link_id"]
    assert renew["account"] == arm["account"]
    release, fresh = play_link._prepare(seat, dict(held, op="leave"), tmp_path)
    assert fresh is None and release == {"op": "play_disarm", "id": arm["id"], "link_id": arm["link_id"]}
    # JavaScript numbers would collapse these two different native sessions.
    changed = dict(seat, session="9007199254740992")
    replacement, new = play_link._prepare(changed, dict(body, session=changed["session"]), tmp_path)
    assert replacement["id"] == arm["id"] and replacement["account"] != arm["account"]
    assert new["link_id"] != pair["link_id"]


def test_browser_cannot_select_an_endpoint_or_admit_itself(tmp_path, tls):
    with portal(_web(tmp_path), tls) as (sessions, request):
        guest = request("POST")[2].split(";", 1)[0]
        admitted = {"graph": "requested-graph", "session": "9007199254740993"}

        def send(body, cookie=guest, **headers):
            status, doc, new = request("POST", cookie, headers={"Content-Type": "application/json", **headers},
                                       body=json.dumps(body), path=play_link.PATH)
            assert new is None and set(doc) == {"error"}
            return status

        assert send(admitted, None) == 403
        assert send(admitted, Origin="https://elsewhere.invalid") == 403
        assert send(admitted, Authorization="Bearer ignored") == 403
        for extra in ({"account": "1"}, {"key_file": "anything"}, {"console_port": 47612},
                      {"actor_slot": 0}, {"identity": "admin"}, {"prefix": "house"},
                      {"op": "play_arm"}, {"link_id": "bad"}, {"session": 9007199254740993},
                      {"session": "01"}, {"session": "1?redirect=true"}, {"graph": []}):
            assert send({**admitted, **extra}) == 400
        with sessions.accounts._conn:
            sessions.accounts._conn.execute("UPDATE play_guest_sessions SET expires_at=0")
        assert send(admitted) == 403
        assert send({**admitted, "link_id": "1" * 32}) == 403
        assert send({**admitted, "link_id": "1" * 32, "op": "leave"}) == 403
