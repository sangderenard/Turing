"""Real Nodus signatures at the application boundary; the library is the existing service artifact."""
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from meowdoku import authored_pages as pages, publication_records as records, publication_reconciliation as sync


def database(path, name):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT)")
        db.executemany("INSERT INTO users VALUES(?,?)", [(1, name), (2, "other")])
    return pages.connect(path)


def bake(db, name, data):
    draft = pages.upload(db, 1, title=name, description="", content=data, content_type="text/plain")
    return draft["id"], pages.bake(db, 1, draft["id"])["id"]


@pytest.fixture
def native(tmp_path, monkeypatch):
    lib = os.environ.get("NODUS_HEADLESS_LIB")
    if not lib:
        pytest.skip("set NODUS_HEADLESS_LIB to a native Nodus artifact built with mesh crypto")
    mesh = sync.Mesh(lib)
    mesh.lib.nodus_mesh_operator.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
                                            ctypes.c_char_p, ctypes.c_size_t]
    ids, dirs = [], []
    for name in ("home", "oracle", "other"):
        folder = tmp_path / name
        op = (ctypes.c_char_p * 2)(b"keygen", os.fsencode(folder))
        report = ctypes.create_string_buffer(8192)
        assert mesh.lib.nodus_mesh_operator(2, op, report, len(report)), report.value
        kid = hashlib.sha256((folder / "epochs/0/node.pub").read_bytes()).hexdigest()
        ids.append(kid)
        dirs.append(folder)
    for this in dirs:
        for folder, kid in zip(dirs, ids):
            if folder != this:
                shutil.copyfile(folder / "epochs/0/node.pub", this / "peers" / (kid + ".pub"))
    return mesh, ids, dirs


def test_partition_rejoin_keeps_both_urls_and_creator_selection(tmp_path, native, monkeypatch):
    mesh, ids, keys = native
    db = database(tmp_path / "receiver.db", "same-name")
    peer = database(tmp_path / "peer.db", "same-name")
    try:
        source, local = bake(db, "home copy", b"home bytes")
        peer_source, remote = bake(peer, "oracle copy", b"oracle bytes")
        unrelated_source, unrelated = bake(peer, "unrelated", b"different work")
        # A trusted region's equal username gives it no relationship to this source.
        # Only the real owner may establish the shared pre-partition source binding.
        with pytest.raises(pages.PageError):
            sync.bind(db, 2, source, ids[1], peer_source, True)
        sync.bind(db, 1, source, ids[1], peer_source, True)
        raw, queue, arrivals = [tmp_path / s for s in ("raw", "queue", "received")]
        for folder in (raw, queue, arrivals):
            folder.mkdir()
        records.export(tmp_path / "peer.db", raw)
        sync.main(["queue", "--records", str(raw), "--source-folder", str(queue), "--reader", ids[0]])
        monkeypatch.setenv("NODUS_MESH_KEYS", str(keys[1]))
        envelopes = []
        for index, path in enumerate(sorted(queue.glob("*.rec"))):
            sealed = mesh.row(1, path.read_bytes())
            signed = mesh.row(2, sealed)
            target = arrivals / f"{index}.arrival"
            target.write_bytes(signed)
            envelopes.append(target)
        monkeypatch.setenv("NODUS_MESH_KEYS", str(keys[0]))
        with pytest.raises(ValueError, match="lineage"):
            sync.ingest(db, tmp_path, envelopes, mesh, ids[2])
        forged = arrivals / "invalid"
        forged.write_bytes(b"NMO1" + bytes.fromhex(ids[1]) + b"not signed")
        with pytest.raises(ValueError, match="signed Nodus"):
            sync.ingest(db, tmp_path, [forged], mesh, ids[1])
        forged.write_bytes(envelopes[0].read_bytes()[:-1] + bytes([envelopes[0].read_bytes()[-1] ^ 1]))
        with pytest.raises(ValueError, match="refused"):
            sync.ingest(db, tmp_path, [forged], mesh, ids[1])
        assert sync.ingest(db, tmp_path, envelopes[-1:], mesh, ids[1]) == []
        assert set(sync.ingest(db, tmp_path, reversed(envelopes), mesh, ids[1])) == {remote, unrelated}
        assert sync.ingest(db, tmp_path, envelopes, mesh, ids[1]) == []
        assert sync.asset(sync.release(db, remote), "index.html")[0] == b"oracle bytes"
        assert pages.read(db, local, site="release")[0] == b"home bytes"
        assert {r["id"] for r in sync.versions(db, source)["releases"]} == {remote, local}
        assert sync.versions(db, source)["default"] == remote
        assert sync.select(db, 1, source, "selected", local)["default"] == local
        with pytest.raises(pages.PageError):
            sync.select(db, 2, source, "selected", remote)
        with pytest.raises(pages.PageError):
            sync.select(db, 1, source, "selected", unrelated)
        assert sync.select(db, 1, source, "newest", None)["default"] == remote
        # Equal source times converge by descending release ID regardless of transport order.
        db.execute("UPDATE authored_pages SET created_at=? WHERE id=?",
                   (sync.release(db, remote)[1]["created_at"], local))
        db.commit()
        assert sync.versions(db, source)["default"] == max(local, remote)
    finally:
        db.close()
        peer.close()
