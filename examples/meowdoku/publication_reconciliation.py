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

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from meowdoku import authored_pages as pages, page_abi, publication_records as records
from meowdoku.state_paths import StatePaths

DIGEST = re.compile(r"[a-f0-9]{64}\Z")
DDL = (
    """CREATE TABLE IF NOT EXISTS mesh_public_releases(
        id TEXT PRIMARY KEY, source_page_id TEXT NOT NULL, writer TEXT NOT NULL,
        manifest_sha256 TEXT NOT NULL, manifest TEXT NOT NULL, record_root TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS mesh_public_sources ON mesh_public_releases(writer,source_page_id)",
    """CREATE TABLE IF NOT EXISTS page_source_writers(
        source_page_id TEXT NOT NULL REFERENCES authored_pages(id),
        writer TEXT NOT NULL, peer_source_id TEXT NOT NULL,
        PRIMARY KEY(source_page_id,writer,peer_source_id))""",
    """CREATE TABLE IF NOT EXISTS page_release_preferences(
        source_page_id TEXT PRIMARY KEY REFERENCES authored_pages(id), selected_release_id TEXT NOT NULL)""",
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
    fields = {"id", "source_page_id", "title", "description", "kind", "created_at", "updated_at",
              "bundle_route", "author", "page_contract", "assets"}
    if not isinstance(page, dict) or set(page) != fields:
        raise ValueError("invalid public release metadata")
    if any(not isinstance(page[k], str) or not pages.PAGE_ID.fullmatch(page[k]) for k in ("id", "source_page_id")):
        raise ValueError("invalid release or source id")
    if page["id"] == page["source_page_id"]:
        raise ValueError("a baked release must have its own id")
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


def ingest(db, product_root, arrivals, mesh, writer):
    """Apply only complete immutable releases; any signed subset can arrive again after a partition."""
    if not isinstance(writer, str) or not DIGEST.fullmatch(writer):
        raise ValueError("expected a pinned 32-byte writer lineage")
    root = Path(product_root).resolve() / "public-page-mesh" / writer
    root.mkdir(parents=True, exist_ok=True)
    for path in arrivals:
        if path.stat().st_size > records.MAX_ITEM:
            raise ValueError("oversized mesh envelope")
        data = mesh.open(path.read_bytes(), writer)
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
            if db.execute("SELECT 1 FROM authored_pages WHERE id=?", (key,)).fetchone():
                raise ValueError(f"release id {key} collides with a local page")
            try:
                for asset in page["assets"].values():
                    _checked(root, asset)
            except FileNotFoundError:
                continue
            db.execute("INSERT INTO mesh_public_releases VALUES(?,?,?,?,?,?)",
                       (key, page["source_page_id"], writer, digest, json.dumps(page), str(root)))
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


def versions(db, source):
    rows = [{"id": r[0], "published_at": r[1]} for r in db.execute(
        "SELECT id,created_at FROM authored_pages WHERE stage='release' AND source_page_id=?", (source,))]
    for key, manifest in db.execute(
            "SELECT r.id,r.manifest FROM mesh_public_releases r JOIN page_source_writers b "
            "ON b.writer=r.writer AND b.peer_source_id=r.source_page_id WHERE b.source_page_id=?", (source,)):
        rows.append({"id": key, "published_at": json.loads(manifest)["created_at"]})
    rows.sort(key=lambda row: (row["published_at"], row["id"]), reverse=True)
    selection = db.execute("SELECT selected_release_id FROM page_release_preferences WHERE source_page_id=?", (source,)).fetchone()
    chosen = selection[0] if selection and any(r["id"] == selection[0] for r in rows) else None
    return {"source_page_id": source, "releases": rows, "strategy": "selected" if chosen else "newest",
            "default": chosen or (rows[0]["id"] if rows else None)}


def _owner(db, actor, source):
    pages._owner(db, actor)
    row = db.execute("SELECT owner_id,source_page_id FROM authored_pages WHERE id=?", (source,)).fetchone()
    if row is None or tuple(row) != (actor, None):
        raise pages.PageError("owned source page not found", 404)


def bind(db, actor, source, writer, peer_source, allow):
    if (not isinstance(writer, str) or not DIGEST.fullmatch(writer) or not isinstance(peer_source, str)
            or not pages.PAGE_ID.fullmatch(peer_source) or type(allow) is not bool):
        raise pages.PageError("invalid source writer binding")
    with db:
        db.execute("BEGIN IMMEDIATE")
        _owner(db, actor, source)
        if allow:
            db.execute("INSERT OR IGNORE INTO page_source_writers VALUES(?,?,?)", (source, writer, peer_source))
        else:
            db.execute("DELETE FROM page_source_writers WHERE source_page_id=? AND writer=? AND peer_source_id=?",
                       (source, writer, peer_source))
    return versions(db, source)


def select(db, actor, source, strategy, key):
    with db:
        db.execute("BEGIN IMMEDIATE")
        _owner(db, actor, source)
        if strategy == "newest" and key is None:
            db.execute("DELETE FROM page_release_preferences WHERE source_page_id=?", (source,))
        elif strategy == "selected" and any(r["id"] == key for r in versions(db, source)["releases"]):
            db.execute("INSERT OR REPLACE INTO page_release_preferences VALUES(?,?)", (source, key))
        else:
            raise pages.PageError("choose newest or an eligible immutable release")
    return versions(db, source)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    send = modes.add_parser("queue", help="prepare U8 records for file_read -> mesh.seal -> mesh.sign")
    send.add_argument("--records", type=Path, required=True)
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
