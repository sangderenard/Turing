"""Account-scoped text turns for a registered Nodus instance.

The host claims a turn over its existing authenticated publication channel.
Only that host's loopback Marble Studio gateway talks to the native terminal.
"""

from contextlib import closing, contextmanager
from html import escape
import json
import sqlite3
import time
from uuid import uuid4

from meowdoku import instance_control, own_nodus_graph as graph, profile_dashboard


PATH = "/api/nodus/own-graph/play"
NEW = PATH + "/new"
PROFILES = PATH + "/profiles"
TURN_SECONDS = 780
QUEUE_SECONDS = 15
RETAIN_SECONDS = 120
DDL = """CREATE TABLE IF NOT EXISTS graph_play_turns (
    owner TEXT NOT NULL, instance TEXT NOT NULL, ticket TEXT NOT NULL,
    command TEXT NOT NULL, phase TEXT NOT NULL, expires REAL NOT NULL,
    result TEXT, PRIMARY KEY(owner, instance, ticket)
)"""


class PlayError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def launch_profiles(db, config, owner):
    """List explicitly provisioned private seats owned by this account."""
    specs = profile_dashboard._config(config)
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='service_instances'").fetchone():
        return []
    profiles = []
    for name, in db.execute(
        "SELECT name FROM service_instances WHERE kind='nodus' "
        "AND state IN ('stopped', 'failed') AND pid IS NULL ORDER BY name"
    ):
        spec = specs.get(name, {})
        profile = spec.get("play_profile")
        if (name != instance_control.ALL and spec.get("enabled", True) is not False
                and spec.get("autostart") is False and isinstance(profile, dict)
                and profile.get("owner") == owner
                and isinstance(profile.get("label"), str) and profile["label"].strip()):
            profiles.append({"instance": name, "label": profile["label"]})
    return profiles


def request_launch(db, config, principal, instance):
    available = [profile["instance"] for profile in launch_profiles(db, config, principal.username)]
    if not isinstance(instance, str) or instance not in available:
        raise PlayError("That private instance is unavailable", 409)
    return instance_control.request(db, instance=instance, action="start",
                                    user_id=principal.user_id, username=principal.username,
                                    reason="Marble Studio New", known=available)


def target(path, owner, instance):
    snapshot = graph.reading(path, owner, instance)
    if not snapshot or not snapshot.get("play"):
        raise PlayError("This instance is not offering play", 404)
    return snapshot


@contextmanager
def turns(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(DDL)
        now = time.time()
        db.execute("DELETE FROM graph_play_turns WHERE expires < ?", (now - RETAIN_SECONDS,))
        yield db, now


def submit(path, owner, instance, line):
    if not isinstance(line, str) or not line.strip() or "\0" in line or len(line.encode("utf-8")) >= 256:
        raise PlayError("Enter a command of at most 255 UTF-8 bytes")
    if not target(path, owner, instance)["play"].get("text"):
        raise PlayError("This instance is not offering a text terminal", 404)
    with turns(path) as (db, now):
        if db.execute("SELECT 1 FROM graph_play_turns WHERE owner=? AND instance=? AND phase IN ('queued','claimed') AND expires>=?",
                      (owner, instance, now)).fetchone():
            raise PlayError("The terminal already has a command in progress", 409)
        ticket = uuid4().hex
        db.execute("INSERT INTO graph_play_turns VALUES (?,?,?,?,?,?,NULL)",
                   (owner, instance, ticket, line, "queued", now + QUEUE_SECONDS))
    return ticket


def claim(path, owner, instance):
    # A publisher that has lost its offer cannot pick up more work.
    if not target(path, owner, instance)["play"].get("text"):
        return None
    with turns(path) as (db, now):
        row = db.execute("SELECT ticket,command FROM graph_play_turns WHERE owner=? AND instance=? AND phase='queued' AND expires>=?",
                         (owner, instance, now)).fetchone()
        if row is None:
            return None
        ticket, command = row
        db.execute("UPDATE graph_play_turns SET phase='claimed', expires=? WHERE owner=? AND instance=? AND ticket=?",
                   (now + TURN_SECONDS, owner, instance, ticket))
    return {"ticket": ticket, "command": command}


def finish(path, owner, instance, ticket, body):
    if set(body) == {"text"} and isinstance(body["text"], str) and len(body["text"].encode("utf-8")) <= 16384:
        phase = "done"
    elif set(body) == {"error"} and isinstance(body["error"], str) and 0 < len(body["error"]) <= 240:
        phase = "failed"
    else:
        raise PlayError("Expected a bounded native terminal reply")
    encoded = json.dumps(body, separators=(",", ":"))
    with turns(path) as (db, now):
        changed = db.execute("UPDATE graph_play_turns SET phase=?, result=?, expires=? "
                             "WHERE owner=? AND instance=? AND ticket=? AND phase='claimed' AND expires>=?",
                                 (phase, encoded, now + RETAIN_SECONDS, owner, instance, ticket, now)).rowcount
        if not changed:
            prior = db.execute("SELECT phase, result FROM graph_play_turns WHERE owner=? AND instance=? AND ticket=? AND expires>=?",
                               (owner, instance, ticket, now)).fetchone()
            if prior is None or tuple(prior) != (phase, encoded):
                raise PlayError("The command is no longer assigned to this terminal", 409)


def status(path, owner, instance, ticket):
    now = time.time()
    row = None
    if path.is_file():
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='graph_play_turns'").fetchone():
                row = db.execute("SELECT phase, expires, result FROM graph_play_turns WHERE owner=? AND instance=? AND ticket=?",
                                 (owner, instance, ticket)).fetchone()
    if row is None:
        raise PlayError("Text command not found", 404)
    phase, expiry, result = row
    if now > expiry:
        error = "The host did not pick up the command" if phase == "queued" else "The terminal reply expired"
        if phase == "claimed":
            error += ". The command may have run."
        return {"state": "expired", "error": error}
    return {"state": phase, **(json.loads(result) if result else {})}


def page(instance, snapshot):
    play = snapshot["play"]
    label = escape(snapshot["label"])
    terminal = ("""
<form><label>Command <input name="command" maxlength="255" autocomplete="off" required></label><button>Send</button></form>
<pre aria-live="polite"></pre>
<script>
const form=document.querySelector('form'), log=document.querySelector('pre'), button=form.querySelector('button');
const turns=location.pathname+'/turns';
async function json(url,options) {
  const response=await fetch(url,{cache:'no-store',...options});
  if(!response.headers.get('Content-Type')?.includes('application/json')) throw Error('The play service is unavailable');
  const body=await response.json();
  if(!response.ok) throw Error(body.error||'The play service refused the command');
  return body;
}
form.onsubmit=async e=>{
  e.preventDefault();
  const command=form.elements.command.value;
  button.disabled=true; log.textContent='> '+command+'\\nWaiting for the instance';
  try {
    const {ticket}=await json(turns,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({command})});
    form.reset();
    for(;;) {
      const reply=await json(turns+'/'+ticket);
      if(reply.state==='done'){log.textContent='> '+command+'\\n'+reply.text;break;}
      if(reply.error)throw Error(reply.error);
      await new Promise(resolve=>setTimeout(resolve,1000));
    }
  } catch(error) {log.textContent=error.message;}
  finally {button.disabled=false;form.elements.command.focus();}
};
</script>""" if play.get("text") else "")
    return (f'<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{label} · Marble Studio</title><h1>{label}</h1>'
            f'<p><a href="{graph.VIEW}?instance={instance}">Graph</a></p>'
            + (terminal or "<p>This instance has no play interface connected to Marble Studio.</p>")).encode()
