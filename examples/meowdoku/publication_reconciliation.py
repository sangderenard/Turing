"""Immutable public releases from a pinned native mesh writer, plus source-owner release selection."""
import argparse
import ctypes
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import sys
import time
import uuid

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from meowdoku import authored_pages as pages, page_abi, publication_records as records
from meowdoku.state_paths import StatePaths

PREFERENCE = b"speaktome.page-bake.selection.v1\n"
DIGEST = re.compile(r"[a-f0-9]{64}\Z")
DDL = (
    """CREATE TABLE IF NOT EXISTS mesh_public_releases(
        id TEXT PRIMARY KEY, source_ref TEXT NOT NULL, writer TEXT NOT NULL,
        manifest_sha256 TEXT NOT NULL, manifest TEXT NOT NULL, record_root TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS mesh_public_sources ON mesh_public_releases(writer,source_ref)",
    """CREATE TABLE IF NOT EXISTS page_source_writers(
        source_page_id TEXT NOT NULL REFERENCES authored_pages(id),
        writer TEXT NOT NULL, peer_source_ref TEXT NOT NULL,
        PRIMARY KEY(source_page_id,writer,peer_source_ref))""",
    """CREATE TABLE IF NOT EXISTS page_release_preferences(
        id TEXT PRIMARY KEY, source_page_id TEXT NOT NULL REFERENCES authored_pages(id),
        selected_release_id TEXT, changed_at REAL NOT NULL, request_id TEXT NOT NULL,
        UNIQUE(source_page_id,request_id))""",
    """CREATE TABLE IF NOT EXISTS mesh_release_preferences(
        id TEXT NOT NULL, writer TEXT NOT NULL, source_ref TEXT NOT NULL,
        selected_release_id TEXT, changed_at REAL NOT NULL, PRIMARY KEY(writer,id))""",
)


def declare(db):
    for statement in DDL:
        db.execute(statement)


class Mesh:
    """Use the same hybrid verification and decryption ABI as nodus.mesh.verify and nodus.mesh.open."""
    def __init__(self, path):
        path = Path(path).resolve(strict=True)
        if os.name == "nt":
            with os.add_dll_directory(str(path.parent)):
                self.lib = ctypes.CDLL(str(path))
        else:
            self.lib = ctypes.CDLL(str(path))
        if self.lib.nodus_mesh_available() != 1:
            raise ValueError("native Nodus mesh crypto unavailable")
        self.lib.nodus_mesh_bound.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        self.lib.nodus_mesh_bound.restype = ctypes.c_uint64
        self.lib.nodus_mesh_row.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                            ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]

    def row(self, operation, data):
        cap = self.lib.nodus_mesh_bound(operation, data, len(data))
        if not 0 < cap <= records.MAX_ITEM:
            raise ValueError("mesh record outside the native bulk limit")
        output, length = ctypes.create_string_buffer(cap), ctypes.c_size_t()
        if not self.lib.nodus_mesh_row(operation, data, len(data), output, cap, ctypes.byref(length)) or not length.value:
            raise ValueError("native mesh refused the record")
        return output[:length.value]

    def open(self, envelope, writer):
        # Verify also handles administrative key records. This input only admits signed data envelopes.
        if envelope[:4] != b"NMS2":
            raise ValueError("expected an original signed Nodus envelope")
        verified = self.row(3, envelope)
        if verified[:36] != b"NMV1" + bytes.fromhex(writer):
            raise ValueError("mesh writer lineage differs from the pinned source")
        opened = self.row(4, verified)
        if opened[:44] != b"NMO1" + verified[4:44] or opened[44:45] != b"\x01":
            raise ValueError("record is unreadable to this mesh reader")
        return opened[45:]


def _manifest(raw):
    page = json.loads(raw[len(records.MANIFEST):])
    fields = {"id", "source_ref", "title", "description", "kind", "created_at", "updated_at",
              "bundle_route", "author", "page_contract", "assets"}
    if not isinstance(page, dict) or set(page) != fields:
        raise ValueError("invalid public release metadata")
    if (not isinstance(page["id"], str) or not pages.PAGE_ID.fullmatch(page["id"])
            or not isinstance(page["source_ref"], str) or not DIGEST.fullmatch(page["source_ref"])):
        raise ValueError("invalid release id or source reference")
    pages._metadata(page["title"], page["description"])
    if not isinstance(page["author"], str) or not 1 <= len(page["author"]) <= 120:
        raise ValueError("invalid public author label")
    if any(type(page[k]) not in (int, float) or not math.isfinite(page[k]) for k in ("created_at", "updated_at")):
        raise ValueError("invalid source timestamp")
    assets, route = page["assets"], page["bundle_route"]
    if not isinstance(assets, dict) or "index.html" not in assets:
        raise ValueError("missing entry asset")
    if page["kind"] == "upload":
        if set(assets) != {"index.html"} or route is not None:
            raise ValueError("invalid uploaded release")
    elif page["kind"] != "bundle" or not isinstance(route, str) or not pages.BUNDLE_URL.fullmatch(route + "index.html"):
        raise ValueError("invalid registered bundle route")
    for path, asset in assets.items():
        if not isinstance(path, str) or not path or "\\" in path or any(s in ("", ".", "..") for s in path.split("/")):
            raise ValueError("invalid public asset path")
        if not isinstance(asset, dict) or set(asset) != {"bytes", "sha256", "records", "content_type"}:
            raise ValueError("invalid asset inventory")
        if (type(asset["bytes"]) is not int or asset["bytes"] < 0 or not isinstance(asset["records"], list)
                or not isinstance(asset["content_type"], str) or not re.fullmatch(r"[\x20-\x7e]{1,160}", asset["content_type"])
                or any(not isinstance(k, str) or not DIGEST.fullmatch(k) for k in [asset["sha256"], *asset["records"]])):
            raise ValueError("invalid public asset bounds or hashes")
    if page["page_contract"] is not None:
        page_abi.validate(page["page_contract"], assets)
    return page


def _blocks(root, asset):
    for key in asset["records"]:
        data = (root / ("0-" + key + ".rec")).read_bytes()
        if not data.startswith(records.BLOB) or hashlib.sha256(data).hexdigest() != key:
            raise ValueError("stored mesh chunk changed")
        yield data[len(records.BLOB):]


def _checked(root, asset, collect=False):
    digest, total = hashlib.sha256(), 0
    chunks = [] if collect else None
    for data in _blocks(root, asset):
        digest.update(data)
        total += len(data)
        if collect:
            chunks.append(data)
    if total != asset["bytes"] or digest.hexdigest() != asset["sha256"]:
        raise ValueError("mesh asset does not match its inventory")
    return b"".join(chunks) if collect else None


def _same_local_bake(db, local, page):
    """A common pre-partition release can be present on both nodes with its original public id."""
    if local["stage"] != "release" or not local["source_page_id"]:
        return False
    fields = ("id", "title", "description", "kind", "author", "created_at", "updated_at", "bundle_route")
    if (any(local[k] != page[k] for k in fields) or records.source_ref(local["source_page_id"]) != page["source_ref"]
            or pages.descriptor(db, local["id"], site="release")["page_contract"] != page["page_contract"]):
        return False
    inventory = json.loads(local["bundle_inventory"]) if local["kind"] == "bundle" else {"index.html": None}
    if inventory.keys() != page["assets"].keys():
        return False
    for name, remote in page["assets"].items():
        data, mime = pages.read(db, local["id"], site="release", path=name)
        if (len(data) != remote["bytes"] or hashlib.sha256(data).hexdigest() != remote["sha256"]
                or mime != remote["content_type"]):
            return False
    return True


def ingest(db, product_root, arrivals, mesh, writer):
    """Apply only complete immutable releases; any signed subset can arrive again after a partition."""
    if not isinstance(writer, str) or not DIGEST.fullmatch(writer):
        raise ValueError("expected a pinned 32-byte writer lineage")
    def verified():
        for path in arrivals:
            if path.stat().st_size > records.MAX_ITEM:
                raise ValueError("oversized mesh envelope")
            yield mesh.open(path.read_bytes(), writer)
    return _apply_verified(db, product_root, verified(), writer)


def _apply_verified(db, product_root, messages, writer):
    root = Path(product_root).resolve() / "public-page-mesh" / writer
    root.mkdir(parents=True, exist_ok=True)
    decisions = []
    for data in messages:
        if data.startswith(PREFERENCE):
            event = json.loads(data[len(PREFERENCE):])
            if (not isinstance(event, dict) or set(event) != {"id", "source_ref", "selected", "changed_at"}
                    or not isinstance(event["id"], str) or not pages.PAGE_ID.fullmatch(event["id"])
                    or not isinstance(event["source_ref"], str) or not DIGEST.fullmatch(event["source_ref"])
                    or (event["selected"] is not None and (not isinstance(event["selected"], str)
                        or not pages.PAGE_ID.fullmatch(event["selected"])))
                    or type(event["changed_at"]) not in (int, float) or not math.isfinite(event["changed_at"])):
                raise ValueError("invalid source selection record")
            decisions.append((event["id"], writer, event["source_ref"], event["selected"], event["changed_at"]))
            continue
        if data.startswith(records.MANIFEST):
            _manifest(data)
            prefix = "1"
        elif data.startswith(records.BLOB):
            prefix = "0"
        else:
            raise ValueError("unexpected public page record")
        records._queue(root, data, prefix)
    applied = []
    with db:
        db.execute("BEGIN IMMEDIATE")
        for event in decisions:
            old = db.execute("SELECT * FROM mesh_release_preferences WHERE writer=? AND id=?", (writer, event[0])).fetchone()
            if old and tuple(old) != event:
                raise ValueError("conflicting immutable source selection")
            db.execute("INSERT OR IGNORE INTO mesh_release_preferences VALUES(?,?,?,?,?)", event)
        for item in root.glob("1-*.rec"):
            raw = item.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if item.name != f"1-{digest}.rec":
                raise ValueError("stored manifest changed")
            page = _manifest(raw)
            key = page["id"]
            existing = db.execute("SELECT writer,manifest_sha256 FROM mesh_public_releases WHERE id=?", (key,)).fetchone()
            if existing:
                if tuple(existing) != (writer, digest):
                    raise ValueError(f"conflicting immutable release id {key}")
                continue
            local = db.execute("SELECT p.*,u.username AS author FROM authored_pages p JOIN users u ON p.owner_id=u.id WHERE p.id=?",
                               (key,)).fetchone()
            if local is not None:
                if not _same_local_bake(db, local, page):
                    raise ValueError(f"release id {key} collides with a local page")
                continue
            try:
                for asset in page["assets"].values():
                    _checked(root, asset)
            except FileNotFoundError:
                continue
            db.execute("INSERT INTO mesh_public_releases VALUES(?,?,?,?,?,?)",
                       (key, page["source_ref"], writer, digest, json.dumps(page), str(root)))
            applied.append(key)
    return applied


def release(db, key):
    row = db.execute("SELECT writer,manifest,record_root FROM mesh_public_releases WHERE id=?", (key,)).fetchone()
    return (row[0], json.loads(row[1]), Path(row[2])) if row else None


def asset(replica, name):
    info = replica[1]["assets"].get(name)
    if info is None:
        raise pages.PageError("page asset not found", 404)
    try:
        return _checked(replica[2], info, collect=True), info["content_type"]
    except (OSError, ValueError):
        raise pages.PageError("page asset unavailable", 503) from None


def public_feed(db, author, limit):
    sql = "SELECT writer,manifest FROM mesh_public_releases"
    args = []
    if author is not None:
        sql += " WHERE json_extract(manifest,'$.author')=? COLLATE NOCASE"
        args.append(author)
    sql += " ORDER BY json_extract(manifest,'$.updated_at') DESC,id DESC LIMIT ?"
    result = []
    for writer, raw in db.execute(sql, (*args, limit)):
        data = json.loads(raw)
        fields = ("id", "title", "description", "kind", "author", "created_at", "updated_at", "page_contract")
        result.append({**{key: data[key] for key in fields}, "stage": "release", "writer": writer})
    return result


def bundle_alias(db, route, path, local_id):
    candidates = db.execute("SELECT id,manifest FROM mesh_public_releases WHERE json_extract(manifest,'$.bundle_route')=? ORDER BY id",
                            (route,)).fetchall()
    if not candidates:
        return None
    digests = set()
    if local_id:
        row = db.execute("SELECT bundle_inventory FROM authored_pages WHERE id=?", (local_id,)).fetchone()
        item = json.loads(row[0]).get(path)
        digests.add(item[1] if item else None)
    for _, raw in candidates:
        item = json.loads(raw)["assets"].get(path)
        digests.add(item["sha256"] if item else None)
    if len(digests) != 1:
        raise pages.PageError("ambiguous versioned asset, use the immutable page URL", 409)
    return candidates[0][0] if None not in digests else None


def versions(db, source):
    rows = [{"id": r[0], "published_at": r[1]} for r in db.execute(
        "SELECT id,created_at FROM authored_pages WHERE stage='release' AND source_page_id=?", (source,))]
    for key, manifest in db.execute(
            "SELECT r.id,r.manifest FROM mesh_public_releases r JOIN page_source_writers b "
            "ON b.writer=r.writer AND b.peer_source_ref=r.source_ref WHERE b.source_page_id=?", (source,)):
        rows.append({"id": key, "published_at": json.loads(manifest)["created_at"]})
    rows.sort(key=lambda row: (row["published_at"], row["id"]), reverse=True)
    # The owner's binding attests this writer's copy of this source, including its owner's selections.
    # Keep imported events in the writer's own table. The joined view grants no local account permission.
    selection = db.execute(
        "SELECT selected_release_id FROM (SELECT changed_at,id,selected_release_id FROM page_release_preferences "
        "WHERE source_page_id=? UNION ALL SELECT e.changed_at,e.id,e.selected_release_id FROM mesh_release_preferences e "
        "JOIN page_source_writers b ON b.writer=e.writer AND b.peer_source_ref=e.source_ref WHERE b.source_page_id=?) "
        "ORDER BY changed_at DESC,id DESC,COALESCE(selected_release_id,'') DESC LIMIT 1", (source, source)).fetchone()
    chosen = selection[0] if selection and any(r["id"] == selection[0] for r in rows) else None
    return {"source_page_id": source, "releases": rows, "strategy": "selected" if chosen else "newest",
            "default": chosen or (rows[0]["id"] if rows else None)}


def _owner(db, actor, source):
    pages._owner(db, actor)
    row = db.execute("SELECT owner_id,source_page_id FROM authored_pages WHERE id=?", (source,)).fetchone()
    if row is None or tuple(row) != (actor, None):
        raise pages.PageError("owned source page not found", 404)


def owner_versions(db, actor, source):
    _owner(db, actor, source)
    source_ref = records.source_ref(source)
    # A replica is a candidate only after native verification and complete public
    # asset ingestion. An equal title or account name never implies a shared source.
    writers = db.execute("""
        SELECT writer, peer_source_ref, MAX(linked) FROM (
            SELECT writer, peer_source_ref, 1 AS linked FROM page_source_writers
            WHERE source_page_id=?
            UNION ALL
            SELECT writer, source_ref, 0 FROM mesh_public_releases WHERE source_ref=?
        ) GROUP BY writer, peer_source_ref ORDER BY writer, peer_source_ref
    """, (source, source_ref))
    return {**versions(db, source), "source_ref": source_ref,
            "writers": [{"writer": writer, "peer_source_ref": peer_source, "linked": bool(linked)}
                        for writer, peer_source, linked in writers]}


def current(db, release_id):
    row = db.execute("SELECT source_page_id FROM authored_pages WHERE id=? AND stage='release'", (release_id,)).fetchone()
    if row:
        return (versions(db, row[0])["default"] if row[0] else None) or release_id
    replica = release(db, release_id)
    if not replica:
        raise pages.PageError("public release not found", 404)
    writer, page, _root = replica
    # A creator can adopt another publication on their own source. Only a bound copy of the SAME
    # original draft can supply a default for a peer's public anchor.
    for (source,) in db.execute("SELECT source_page_id FROM page_source_writers WHERE writer=? AND peer_source_ref=?",
                                (writer, page["source_ref"])):
        if records.source_ref(source) == page["source_ref"]:
            return versions(db, source)["default"] or release_id
    return release_id


def bind(db, actor, source, writer, peer_source, allow):
    if (not isinstance(writer, str) or not DIGEST.fullmatch(writer) or not isinstance(peer_source, str)
            or not DIGEST.fullmatch(peer_source) or type(allow) is not bool):
        raise pages.PageError("invalid source writer binding")
    with db:
        db.execute("BEGIN IMMEDIATE")
        _owner(db, actor, source)
        if allow:
            db.execute("INSERT OR IGNORE INTO page_source_writers VALUES(?,?,?)", (source, writer, peer_source))
        else:
            db.execute("DELETE FROM page_source_writers WHERE source_page_id=? AND writer=? AND peer_source_ref=?",
                       (source, writer, peer_source))
    return owner_versions(db, actor, source)


def select(db, actor, source, strategy, key, request_id=None):
    if request_id is not None and (not isinstance(request_id, str) or not 1 <= len(request_id) <= 128):
        raise pages.PageError("invalid selection request id")
    with db:
        db.execute("BEGIN IMMEDIATE")
        _owner(db, actor, source)
        if not ((strategy == "newest" and key is None) or
                (strategy == "selected" and any(r["id"] == key for r in versions(db, source)["releases"]))):
            raise pages.PageError("choose newest or an eligible immutable release")
        old = db.execute("SELECT selected_release_id FROM page_release_preferences WHERE source_page_id=? AND request_id=?",
                         (source, request_id)).fetchone()
        if old and old[0] != key:
            raise pages.PageError("selection request id was already used for another choice", 409)
        if not old:
            event_id = uuid.uuid4().hex
            db.execute("INSERT INTO page_release_preferences VALUES(?,?,?,?,?)",
                       (event_id, source, key, time.time(), request_id or event_id))
    return versions(db, source)


def preference_records(db):
    for event_id, source, selected, changed_at in db.execute(
            "SELECT id,source_page_id,selected_release_id,changed_at FROM page_release_preferences"):
        event = {"id": event_id, "source_ref": records.source_ref(source),
                 "selected": selected, "changed_at": changed_at}
        yield event_id, PREFERENCE + json.dumps(event, sort_keys=True).encode()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    send = modes.add_parser("queue", help="prepare U8 records for file_read -> mesh.seal -> mesh.sign")
    send.add_argument("--records", type=Path, required=True)
    send.add_argument("--accounts-db", type=Path, required=True)
    send.add_argument("--source-folder", type=Path, required=True)
    send.add_argument("--reader", action="append", required=True)
    recv = modes.add_parser("ingest", help="verify original file_write signed envelopes and apply complete releases")
    recv.add_argument("--headless-lib", type=Path, required=True)
    recv.add_argument("--state-dir", type=Path, required=True)
    recv.add_argument("--arrivals", type=Path, required=True)
    recv.add_argument("--writer", required=True)
    args = parser.parse_args(argv)
    if args.action == "queue":
        if not all(DIGEST.fullmatch(r) for r in args.reader):
            parser.error("invalid Nodus reader lineage")
        header = b"NRS1" + struct.pack("<I", len(args.reader)) + b"".join(bytes.fromhex(r) for r in args.reader)
        with closing(sqlite3.connect(args.accounts_db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for _, data in preference_records(db):
                records._queue(args.source_folder, header + data, "2")
        for f in sorted(args.records.glob("*.rec")):
            data = f.read_bytes()
            if not data.startswith((records.MANIFEST, records.BLOB)) or len(header) + len(data) > records.MAX_ITEM:
                raise ValueError("invalid outbound publication record")
            records._queue(args.source_folder, header + data, "1" if data.startswith(records.MANIFEST) else "0")
        return
    paths = StatePaths(args.state_dir)
    if not paths.accounts_db.is_file() or not args.arrivals.is_dir():
        parser.error("existing account database and arrival folder required")
    with closing(pages.connect(paths.accounts_db)) as db:
        print(json.dumps(ingest(db, paths.products_dir, args.arrivals.glob("*.arrival"),
                                Mesh(args.headless_lib), args.writer)))


if __name__ == "__main__":
    main()
