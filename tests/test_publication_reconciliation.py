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
            sync.bind(db, 2, source, ids[1], records.source_ref(peer_source), True)
        sync.bind(db, 1, source, ids[1], records.source_ref(peer_source), True)
        raw, queue, arrivals = [tmp_path / s for s in ("raw", "queue", "received")]
        for folder in (raw, queue, arrivals):
            folder.mkdir()
        records.export(tmp_path / "peer.db", raw)
        sync.main(["queue", "--records", str(raw), "--accounts-db", str(tmp_path / "peer.db"), "--source-folder", str(queue), "--reader", ids[0]])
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
        assert pages.read(db, remote, site="release")[0] == b"oracle bytes"
        assert pages.descriptor(db, remote, site="release")["writer"] == ids[1]
        assert pages.release_product_shell(db, remote, "https://example.test").count(remote.encode()) == 2
        assert {p["id"] for p in pages.listing(db, site="release")} == {local, remote, unrelated}
        assert {p["id"] for p in pages.listing(db, site="release", mine=True, actor=1)} == {local, source}
        assert sync.current(db, local) == remote
        assert sync.current(db, unrelated) == unrelated
        assert {r["id"] for r in sync.versions(db, source)["releases"]} == {remote, local}
        assert sync.versions(db, source)["default"] == remote
        assert sync.select(db, 1, source, "selected", local, "request-1")["default"] == local
        assert sync.select(db, 1, source, "selected", local, "request-1")["default"] == local
        with pytest.raises(pages.PageError, match="already used"):
            sync.select(db, 1, source, "selected", remote, "request-1")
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


def test_common_baseline_and_choices_converge_both_directions(tmp_path, native, monkeypatch):
    mesh, kids, keys = native
    roots = [tmp_path / "region-a", tmp_path / "region-b"]
    for root in roots:
        root.mkdir()
    stores = [database(root / "accounts.db", "creator") for root in roots]
    try:
        # Seed both regions identically BEFORE the partition. The release that was public in
        # that baseline will be exported by both writers and must not block their later bakes.
        _, earlier = bake(stores[0], "Existing release", b"before split")
        draft = pages.upload(stores[0], 1, title="Shared source", description="",
                             content=b"one source", content_type="text/plain")["id"]
        stores[0].backup(stores[1])
        for idx, db in enumerate(stores):
            sync.bind(db, 1, draft, kids[1-idx], records.source_ref(draft), True)
        ids = [pages.bake(db, 1, draft)["id"] for db in stores]
        assert ids[0] != ids[1]
        for db, key in zip(stores, ids):
            assert sync.current(db, key) == key

        def rejoin(sender, receiver):
            origin = roots[sender]
            raw, queue = origin / "plain", origin / "queued"
            raw.mkdir(exist_ok=True)
            queue.mkdir(exist_ok=True)
            records.export(origin / "accounts.db", raw)
            sync.main(["queue", "--accounts-db", str(origin / "accounts.db"), "--records", str(raw),
                       "--source-folder", str(queue), "--reader", kids[receiver]])
            monkeypatch.setenv("NODUS_MESH_KEYS", str(keys[sender]))
            envelopes = []
            for item in sorted(queue.glob("*.rec")):
                body = mesh.row(2, mesh.row(1, item.read_bytes()))
                path = roots[receiver] / (hashlib.sha256(body).hexdigest() + ".arrival")
                path.write_bytes(body)
                envelopes.append(path)
            monkeypatch.setenv("NODUS_MESH_KEYS", str(keys[receiver]))
            return sync.ingest(stores[receiver], roots[receiver] / "products", reversed(envelopes), mesh, kids[sender])

        assert rejoin(0, 1) == [ids[0]]
        assert rejoin(1, 0) == [ids[1]]
        newest = sync.versions(stores[0], draft)["default"]
        assert newest == sync.versions(stores[1], draft)["default"]
        other = next(key for key in ids if key != newest)
        for db in stores:
            assert all(sync.current(db, key) == newest for key in ids)
            assert pages.read(db, earlier, site="release")[0] == b"before split"
        sync.select(stores[0], 1, draft, "selected", other, "creator-picked")
        assert rejoin(0, 1) == []
        assert all(sync.current(db, key) == other for db in stores for key in ids)
        sync.select(stores[1], 1, draft, "newest", None, "back-to-newest")
        assert rejoin(1, 0) == []
        assert all(sync.current(db, key) == newest for db in stores for key in ids)
        for db in stores:
            assert [pages.read(db, key, site="release")[0] for key in ids] == [b"one source"] * 2
    finally:
        for db in stores:
            db.close()


def test_http_creator_control_and_immutable_public_urls(tmp_path, monkeypatch):
    import http.client
    from http.server import ThreadingHTTPServer
    import json
    import threading
    from meowdoku import server

    monkeypatch.delenv("SPEAKTOME_PUBLIC_ORIGIN", raising=False)
    monkeypatch.setenv("SPEAKTOME_PRODUCT_ORIGIN", "https://products.test")
    web = tmp_path / "web"
    web.mkdir()
    (web / "boards.json").write_text('{"boards":[],"levels":{}}')
    sessions = server.Sessions(web, None)
    sessions.access.lookup = lambda _: None
    with sessions.accounts.lock:
        con = sessions.accounts._conn
        for uid, name in enumerate(("creator", "other"), 1):
            con.execute("INSERT INTO users VALUES(?,?,?,NULL,0)", (uid, name, "fixture"))
            con.execute("INSERT INTO sessions VALUES(?,?,0,9999999999)", (f"user-{uid}", uid))
        con.commit()
    db = pages.connect(sessions.accounts_db)
    source, released = bake(db, "Fixture", b"public bytes")
    db.close()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(sessions))
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": .01})
    thread.start()

    def request(method, path, host="site.test", actor=None, body=None):
        client = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=6)
        headers = {"Host": host, "X-Forwarded-For": "192.0.2.5", "X-Forwarded-Proto": "https"}
        if actor:
            headers["Cookie"] = f"{server.ACCOUNT_COOKIE}=user-{actor}"
        if body is not None:
            headers.update({"Origin": "https://" + host, "Content-Type": "application/json"})
        try:
            client.request(method, path, headers=headers, body=json.dumps(body) if body is not None else None)
            response = client.getresponse()
            return response.status, response.getheader("Location"), response.read()
        finally:
            client.close()

    try:
        state = json.loads(request("GET", "/api/pages/" + source + "/releases", actor=1)[2])
        assert state["default"] == released
        choice = {"strategy": "selected", "release_id": released, "request_id": "http-choice"}
        url = "/api/pages/" + source + "/default"
        assert request("POST", url, actor=2, body=choice)[0] == 404
        assert json.loads(request("POST", url, actor=1, body=choice)[2])["strategy"] == "selected"
        anchor = "/p/" + released + "/"
        assert request("GET", anchor + "?view=current")[:2] == (307, anchor + "?view=product")
        assert request("GET", anchor + "?view=product")[0] == 200
        assert request("GET", anchor)[:2] == (307, "https://products.test" + anchor)
        assert request("GET", anchor, host="products.test")[2] == b"public bytes"
        assert request("GET", "/p/" + source + "/?view=current")[0] == 404
    finally:
        httpd.shutdown()
        thread.join()
        httpd.server_close()
        sessions.accounts._conn.close()
