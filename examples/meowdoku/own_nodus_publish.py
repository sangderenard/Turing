"""Publish a local Nodus graph to the signed-in account's Meowdoku view."""

import argparse
import json
from pathlib import Path
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from meowdoku.own_nodus_graph import FEED, MAX_BYTES, REGISTER, VIEW, _graph, instance_id


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Publisher:
    """One account-authenticated registration, with an idempotent client instance ID."""

    def __init__(self, origin, session_file, label, *, instance=None, play_port=None):
        target = urlsplit(origin)
        if (target.scheme != "https" or not target.hostname or target.username or target.password or
                target.path not in ("", "/") or target.query or target.fragment):
            raise ValueError("Expected the HTTPS origin of Meowdoku")
        with Path(session_file).open(encoding="utf-8") as file:
            credential = file.read(4097).strip()
        if not credential or len(credential) > 4096 or any(not 32 < ord(c) < 127 for c in credential):
            raise ValueError("Invalid session credential")
        self.origin = f"https://{target.netloc}"
        self.instance = instance_id(instance) if instance is not None else uuid4().hex
        self.label = label
        if play_port is not None and not 1024 <= play_port <= 65535:
            raise ValueError("Expected a local Marble Studio gateway port")
        self.play_port = play_port
        self.text_ready = threading.Event()
        self.feed = f"{FEED}/{self.instance}"
        self.view = f"{self.origin}{VIEW}?instance={self.instance}"
        self._headers = {"Authorization": f"Bearer {credential}", "Content-Type": "application/json"}
        self._opener = build_opener(NoRedirect())
        self._graph_id = None

    def _post(self, path, body, expected):
        request = Request(self.origin + path, data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
                          headers=self._headers)
        with self._opener.open(request, timeout=5) as response:
            if response.status != expected:
                raise ValueError("Meowdoku did not accept the graph request")
            return json.loads(response.read(MAX_BYTES + 1))

    def register(self):
        self._post(REGISTER, {"instance": self.instance, "label": self.label}, 201)

    def publish(self, local_port, *, prediction=None):
        if not 1024 <= local_port <= 65535:
            raise ValueError("Expected a local graph page port")
        local = f"http://127.0.0.1:{local_port}/api/graph"
        with self._opener.open(local, timeout=4) as response:
            body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise ValueError("Local graph is too large")
        reading = json.loads(body)
        if prediction is not None:
            reading["prediction"] = prediction(reading)
        snapshot = _graph(reading)
        # A graph reading alone grants no access to the host's player or narrator.
        snapshot.pop("play", None)
        if self.play_port is not None:
            try:
                url = f"http://127.0.0.1:{self.play_port}/api/play"
                with self._opener.open(url, timeout=1) as response:
                    play = json.loads(response.read(4096))
                if isinstance(play, dict) and all(type(play.get(mode)) is bool for mode in ("shaders", "text")):
                    same = play.get("graph") == snapshot["id"]
                    shaders = play["shaders"] and same
                    text = play["text"] and (same or "graph" not in play)
                    snapshot["play"] = {"shaders": shaders, "text": text}
                    if same and (shaders or text):
                        for name in ("open_slots", "public_slots", "reserved_slots"):
                            slots = play.get(name)
                            if type(slots) is int and 0 <= slots <= 4096:
                                snapshot["play"][name] = slots
            except (OSError, ValueError):
                pass
        if self._graph_id is not None and snapshot["id"] != self._graph_id:
            raise ValueError("The local graph was replaced")
        self._post(self.feed, snapshot, 202)
        self._graph_id = snapshot["id"]
        if snapshot.get("play", {}).get("text") and "public_slots" not in snapshot["play"]:
            self.text_ready.set()
        else:
            self.text_ready.clear()

    def relay_text(self, stop):
        route = f"{FEED}/play/{self.instance}"
        while not stop.wait(1):
            if not self.text_ready.is_set():
                continue
            try:
                turn = self._post(route + "/claim", {}, 200)["turn"]
                if turn is None:
                    continue
                ticket = instance_id(turn["ticket"])
                reply = self._text_turn(turn["command"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            # Retrying a reply is safe. A claimed command is never sent twice.
            for _ in range(3):
                try:
                    self._post(f"{route}/turns/{ticket}/result", reply, 200)
                    break
                except (OSError, ValueError):
                    if stop.wait(1):
                        break

    def _text_turn(self, command):
        url = f"http://127.0.0.1:{self.play_port}/api/play/text"
        request = Request(url, data=json.dumps({"command": command}).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(request, timeout=750) as response:
                while line := response.readline(128 * 1024):
                    event = json.loads(line)
                    if event.get("done") is True:
                        return {"text": event["text"]}
                    if event.get("error"):
                        return {"error": "The native adventure could not complete the command"}
        except HTTPError as error:
            if error.code == 409:
                return {"error": "The native terminal is occupied"}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return {"error": "The native terminal did not finish the command. It may have run."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int, help="Local Nodus graph page port")
    parser.add_argument("origin", help="HTTPS origin of Meowdoku")
    parser.add_argument("--session-file", required=True, type=Path, help="Existing authorized Play session endpoint credential")
    parser.add_argument("--label", help="Label to show on the owner's page")
    parser.add_argument("--instance", help="Keep this registration ID when restarting the publisher")
    parser.add_argument("--play-port", type=int, help="Read playable modes from this host's loopback Marble Studio gateway")
    parser.add_argument("--announce-registration", action="store_true", help="Print the view URL before waiting for a snapshot")
    parser.add_argument("--startup-timeout", type=float, default=90, help="Seconds to wait for the first graph reading")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Expected a local graph page port")
    if not 1 <= args.startup_timeout <= 600:
        parser.error("Expected a startup timeout between 1 and 600 seconds")
    try:
        publisher = Publisher(args.origin, args.session_file, args.label or f"Nodus on port {args.port}",
                              instance=args.instance, play_port=args.play_port)
        publisher.register()
    except HTTPError as error:
        print(f"Meowdoku registration refused (HTTP {error.code}).", flush=True)
        return 1
    except (URLError, OSError, ValueError):
        print("Could not register with Meowdoku.", flush=True)
        return 1
    if args.announce_registration:
        print("Registered " + publisher.view, flush=True)
    stop = threading.Event()
    if args.play_port is not None:
        threading.Thread(target=publisher.relay_text, args=(stop,), daemon=True).start()
    announced = False
    failures = 0
    opening_deadline = time.monotonic() + args.startup_timeout
    last_failure = "no graph reading"
    while failures < 10 if announced else time.monotonic() < opening_deadline:
        try:
            publisher.publish(args.port)
            if not announced:
                print(publisher.view, flush=True)
                announced = True
            failures = 0
        except HTTPError as error:
            if error.code in (401, 403, 404) and error.url == publisher.origin + publisher.feed:
                stop.set()
                print(f"Owned graph publication refused (HTTP {error.code}).", file=sys.stderr)
                return 1
            last_failure = f"HTTP {error.code} from {'Meowdoku' if error.url == publisher.origin + publisher.feed else 'Nodus'}"
            failures += 1
        except (ValueError, TypeError, KeyError) as error:
            last_failure = f"invalid graph reading ({type(error).__name__})"
            failures += 1
        except (URLError, OSError) as error:
            last_failure = f"graph connection failed ({type(error).__name__})"
            failures += 1
        time.sleep(2)
    stop.set()
    print(f"Could not publish the local graph: {last_failure}.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
