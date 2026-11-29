import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from meowdoku import authored_pages as pages, publication_records as records


def database(root, username):
    root.mkdir()
    path = root / "accounts.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE users(id INTEGER PRIMARY KEY,username TEXT,password_hash TEXT)")
        db.execute("INSERT INTO users VALUES(1,?,'PRIVATE-CREDENTIAL')", (username,))
    return path


def release(db, title, body):
    draft = pages.upload(db, 1, title=title, description="", content=body, content_type="text/plain")
    first = pages.bake(db, 1, draft["id"])
    assert pages.bake(db, 1, draft["id"]) == first
    return first["id"]


def test_offline_bakes_survive_reordered_duplicate_and_delayed_arrivals(tmp_path, monkeypatch):
    monkeypatch.setattr(records.state_broadcast, "CHUNK_BYTES", 3)
    combined = []
    expected = set()
    for author in ("alice", "bob"):
        root = tmp_path / author
        path = database(root, author)
        db = pages.connect(path)
        draft = pages.upload(db, 1, title="hidden", description="", content=b"UNPUBLISHED", content_type="text/plain")
        key = release(db, author, (author * 4).encode())
        expected.add(key)
        feed = root / "source"
        feed.mkdir()
        try:
            with pytest.raises(ValueError, match="immutable"):
                records.export(path, feed, draft["id"])
            records.export(path, feed)
            files = list(feed.glob("*.rec"))
            exported = b"".join(f.read_bytes() for f in files)
            assert b"PRIVATE-CREDENTIAL" not in exported and b"UNPUBLISHED" not in exported
            assert b"owner_id" not in exported and b"bundle_root" not in exported
            source = db.execute("SELECT source_page_id FROM authored_pages WHERE id=?", (key,)).fetchone()[0]
            assert source.encode() not in exported and b"source_ref" in exported
            assert records.export(path, feed) == records.export(path, feed)
            combined.extend(files)
        finally:
            db.close()
    arrivals = tmp_path / "receive"
    arrivals.mkdir()
    # file_write chooses new arrival names. Neither originating filename nor arrival order is an identity.
    received = []
    for index, src in enumerate(reversed(combined + combined[:2])):
        dst = arrivals / f"{index:08}.arrival"
        dst.write_bytes(src.read_bytes())
        received.append(dst)
    complete = records.inspect(received)
    assert {r["id"] for r in complete if r["complete"]} == expected
    no_chunks = [p for p in received if p.read_bytes().startswith(records.MANIFEST)]
    assert all(r["missing_records"] and not r["complete"] for r in records.inspect(no_chunks))


def test_bundle_uses_only_registered_release_bytes(tmp_path):
    path = database(tmp_path / "home", "alice")
    db = pages.connect(path)
    ws = tmp_path / "workspaces"
    bundle = ws / "ws1/site/programs/x/versions/v1"
    bundle.mkdir(parents=True)
    assets = {"index.html": b"<canvas></canvas>", "x.wgsl": b"actual shader"}
    for name, body in assets.items():
        (bundle / name).write_bytes(body)
    (bundle / "unlisted.txt").write_bytes(b"SECRET-LOCAL-FILE")
    (bundle / "bundle.json").write_text(json.dumps({
        "schema": "turing-program-bundle-v1", "page": {"path": "index.html", "url": "/site/programs/x/versions/v1/index.html"},
        "program": {"title": "Fixture"}, "artifacts": [
            {"path": k, "sha256": hashlib.sha256(v).hexdigest(), "bytes": len(v)} for k, v in assets.items()]}))
    db.execute("CREATE TABLE workspace_volumes(volume_id TEXT PRIMARY KEY, root TEXT NOT NULL)")
    db.execute("CREATE TABLE workspace_leases(workspace_id TEXT PRIMARY KEY,volume_id TEXT,owner_id INTEGER,state TEXT,measured_bytes INTEGER)")
    db.execute("INSERT INTO workspace_volumes VALUES('v',?)", (str(ws),))
    db.execute("INSERT INTO workspace_leases VALUES('ws1','v',1,'active',1000000)")
    db.commit()
    try:
        key = pages.bake(db, 1, pages.register_bundle(db, 1, "ws1", bundle)["id"])["id"]
    finally:
        db.close()
    source = tmp_path / "queue"
    source.mkdir()
    assert records.export(path, source)[0]["id"] == key
    assert records.inspect(source.glob("*.rec"))[0]["complete"]
    sent = b"".join(p.read_bytes() for p in source.glob("*.rec"))
    assert b"SECRET-LOCAL-FILE" not in sent and b"actual shader" in sent
    (bundle / "x.wgsl").write_bytes(b"damaged")
    with pytest.raises(pages.PageError):
        records.export(path, source)
