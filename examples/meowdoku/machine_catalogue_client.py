"""Read approved identities for a native Play seat. Stdout carries only ID/revision pairs."""

import json
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

if __package__:
    from .machine_catalogue import KEY, MAX_FILE, REVISION, ROUTE, encode, write
else:
    from machine_catalogue import KEY, MAX_FILE, REVISION, ROUTE, encode, write


class SameEndpoint(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "Unexpected redirect", headers, fp)


def _fetch(path, limit):
    origin = urllib.parse.urlsplit(os.environ["MEOWDOKU_MACHINE_OBJECT_URL"])
    if origin.scheme != "https" or not origin.hostname or origin.username or origin.password or origin.path not in ("", "/") or origin.query or origin.fragment:
        raise ValueError("Expected the HTTPS origin of Meowdoku")
    with Path(os.environ["MEOWDOKU_MACHINE_OBJECT_SESSION_FILE"]).open(encoding="utf-8") as source:
        token = source.read(4097).strip()
    if not token or len(token) > 4096 or any(not 32 < ord(c) < 127 for c in token):
        raise ValueError("Invalid Play session credential")
    request = urllib.request.Request(f"https://{origin.netloc}{path}", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.build_opener(SameEndpoint()).open(request, timeout=5) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("The approved catalogue is too large")
    return json.loads(data)


def approved():
    entries = _fetch(ROUTE, 1 << 20)["entries"]
    return [(item["id"], item["revision"]) for item in entries
            if KEY.fullmatch(item["id"]) and REVISION.fullmatch(item["revision"])]


def download(folder):
    """Fetch approved revisions into a new catalogue directory for map authoring."""
    import hashlib

    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    for identity, revision in approved():
        reply = _fetch(f"{ROUTE}/{identity}/{revision}", MAX_FILE)
        definition = reply["definition"]
        if (definition["id"] != identity or definition.pop("revision") != revision or
                hashlib.sha256(encode(definition)).hexdigest() != revision):
            raise ValueError(f"Meowdoku returned a different revision of {identity}")
        written = write(root, reply["category"], identity, definition["title"], definition["graph"],
                        tool=definition["tool"], finishes=definition["finishes"], group=reply["group"])
        if written != revision:
            raise ValueError(f"Unsupported machine definition format for {identity}")


if __name__ == "__main__":
    try:
        entries = approved()
    except (ValueError, OSError, TypeError, KeyError):
        raise SystemExit(1) from None
    for identity, revision in entries:
        print(identity, revision)
