"""Machine Sim definition files and the account-filtered Studio catalogue."""

import hashlib
import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


ROUTE = "/api/studio/machine-objects"
SCHEMA = "machine-sim.object.v1"
KEY = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
REVISION = re.compile(r"[0-9a-f]{64}\Z")
GROUPS = {"member", "dev", "operator", "admin", "nodus"}
MAX_FILE = 32 * 1024 * 1024


def encode(value):
    def record(item):
        if is_dataclass(item):
            return asdict(item)
        raise TypeError(f"Unsupported machine graph field: {type(item).__name__}")

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      default=record).encode("utf-8")


def _replace(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def write(root, category, identity, title, graph, *, tool=False, finishes=None, group="dev"):
    """Export the actual machine graph, including the machine's own identities and declarations."""
    if not KEY.fullmatch(category) or not KEY.fullmatch(identity) or group not in GROUPS:
        raise ValueError("Invalid machine object identity or permission group")
    if (not isinstance(title, str) or not title.strip() or len(title) > 100 or any(ord(c) < 32 for c in title)
            or not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or not graph["nodes"]
            or not isinstance(graph.get("edges"), list)):
        raise ValueError("Invalid machine object title or graph")
    definition = dict(schema=SCHEMA, id=identity, title=title, tool=tool, finishes=finishes or {}, graph=graph)
    revision = hashlib.sha256(encode(definition)).hexdigest()
    data = encode({**definition, "revision": revision})
    if len(data) > MAX_FILE:
        raise ValueError("Machine object file is too large")
    folder = Path(root) / category / identity
    folder.mkdir(parents=True, exist_ok=True)
    _replace(folder / f"{revision}.machine.json", data)
    _replace(folder / "current.json", encode({"revision": revision, "group": group, "title": title}))
    return revision


class Catalogue:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()

    def _read(self, path):
        if not path.resolve().is_relative_to(self.folder):
            raise ValueError("Machine object path is outside the catalogue")
        with path.open("rb") as source:
            raw = source.read(MAX_FILE + 1)
        if len(raw) > MAX_FILE:
            raise ValueError("Machine object file is too large")
        return json.loads(raw)

    def _definitions(self, groups=None):
        seen = set()
        for path in sorted(self.folder.glob("*/*/current.json")):
            identity = path.parent.name
            if not KEY.fullmatch(identity) or not KEY.fullmatch(path.parent.parent.name) or identity in seen:
                raise ValueError("Invalid or duplicate machine object ID")
            seen.add(identity)
            current = self._read(path)
            revision, group = current.get("revision"), current.get("group")
            if not isinstance(revision, str) or not REVISION.fullmatch(revision) or group not in GROUPS:
                raise ValueError("Invalid machine object revision or permission group")
            if groups is None or group in groups:
                yield identity, revision, group, path.parent / f"{revision}.machine.json", current.get("title")

    def _definition(self, identity, revision, path):
        data = self._read(path)
        stored = data.pop("revision", None)
        graph = data.get("graph")
        if (stored != revision or data.get("id") != identity or data.get("schema") != SCHEMA
                or not isinstance(data.get("title"), str) or not data["title"].strip() or len(data["title"]) > 100
                or any(ord(c) < 32 for c in data["title"]) or type(data.get("tool")) is not bool
                or not isinstance(data.get("finishes"), dict) or not isinstance(graph, dict)
                or not isinstance(graph.get("nodes"), list) or not graph["nodes"] or not isinstance(graph.get("edges"), list)
                or hashlib.sha256(encode(data)).hexdigest() != revision):
            raise ValueError("Invalid or changed machine definition")
        return {**data, "revision": revision}

    def entries(self, groups):
        return [{"id": identity, "revision": revision, "title": title or self._definition(identity, revision, path)["title"]}
                for identity, revision, _, path, title in self._definitions(groups) if path.is_file()]

    def documents(self, groups=None):
        for identity, revision, _, path, _ in self._definitions(groups):
            yield self._definition(identity, revision, path)

    def get(self, identity, revision, groups):
        for key, current, group, path, _ in self._definitions(groups):
            if (key, current) == (identity, revision):
                return {"definition": self._definition(key, current, path), "group": group,
                        "category": path.parent.parent.name}
        raise KeyError(identity)


def respond(handler, path, root):
    principal = handler._principal()
    if not principal.user_id or "play" not in handler._caps():
        return handler._json({"error": "An authorized Play account is required"}, 403)
    if not root:
        return handler._json({"error": "The Machine Sim catalogue is unavailable"}, 503)
    store = Catalogue(root)
    try:
        if path == ROUTE:
            return handler._json({"entries": store.entries(principal.groups)})
        key = path.removeprefix(ROUTE + "/").split("/")
        if len(key) != 2 or not KEY.fullmatch(key[0]) or not REVISION.fullmatch(key[1]):
            return handler._json({"error": "Unknown machine definition"}, 404)
        return handler._json(store.get(*key, principal.groups))
    except KeyError:
        return handler._json({"error": "Unknown machine definition"}, 404)
    except (ValueError, OSError, TypeError, AttributeError):
        return handler._json({"error": "The Machine Sim catalogue is unavailable"}, 503)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Publish an authored Machine Sim graph to an object directory")
    parser.add_argument("directory", type=Path)
    parser.add_argument("category")
    parser.add_argument("id")
    parser.add_argument("title")
    parser.add_argument("machine", type=Path, help="Existing exported Machine Sim graph JSON")
    parser.add_argument("--group", choices=sorted(GROUPS), default="dev")
    parser.add_argument("--tool", action="store_true")
    args = parser.parse_args()
    graph = json.loads(args.machine.read_text(encoding="utf-8"))
    print(write(args.directory, args.category, args.id, args.title, graph, tool=args.tool, group=args.group))
