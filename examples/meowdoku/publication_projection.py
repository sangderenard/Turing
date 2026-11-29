"""Continuously reconcile one node's public bakes over its configured Nodus file rows."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from meowdoku import authored_pages, nodus_service, publication_records as records
from meowdoku import publication_reconciliation as reconciliation
from meowdoku.state_paths import StatePaths

ACK = b"speaktome.page-bake.received.v1\n"
RETRY_SECONDS = 300


class Projection:
    def __init__(self, paths, accounts_db, peer, source, arrivals, mesh):
        if not reconciliation.DIGEST.fullmatch(peer):
            raise ValueError("expected a pinned Nodus peer lineage")
        self.peer, self.mesh = peer, mesh
        self.paths, self.accounts_db = paths, Path(accounts_db).resolve(strict=True)
        self.source, self.arrivals = Path(source).resolve(strict=True), Path(arrivals).resolve(strict=True)
        if not self.source.is_dir() or not self.arrivals.is_dir() or self.source == self.arrivals:
            raise ValueError("two distinct existing file row directories required")
        self.header = b"NRS1" + struct.pack("<I", 1) + bytes.fromhex(peer)
        self.store = paths.products_dir / "public-page-outbox" / peer
        self.store.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.store / "delivery.db")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS exported (release TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS outbound (
                digest TEXT PRIMARY KEY, prefix TEXT NOT NULL, attempted REAL, received INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS arrivals (
                name TEXT PRIMARY KEY, size INTEGER, modified INTEGER, checked REAL, error TEXT);
        """)

    def close(self):
        self.db.close()

    def remember(self, prefix, data):
        digest = hashlib.sha256(data).hexdigest()
        if not self.db.execute("SELECT 1 FROM outbound WHERE digest=?", (digest,)).fetchone():
            records._queue(self.store, data, prefix)
            self.db.execute("INSERT INTO outbound(digest,prefix) VALUES(?,?)", (digest, prefix))

    def collect(self, accounts):
        for key, in accounts.execute("SELECT id FROM authored_pages WHERE stage='release' AND source_page_id IS NOT NULL"):
            if self.db.execute("SELECT 1 FROM exported WHERE release=?", (key,)).fetchone():
                continue
            with tempfile.TemporaryDirectory(dir=self.store) as stage:
                folder = Path(stage)
                records.export(self.accounts_db, folder, key)
                with self.db:
                    for path in folder.glob("*.rec"):
                        self.remember(path.name[0], path.read_bytes())
                    self.db.execute("INSERT INTO exported VALUES(?)", (key,))
        with self.db:
            for _, data in reconciliation.preference_records(accounts):
                self.remember("2", data)

    def receive(self, accounts, now):
        for path in sorted(self.arrivals.glob("*.arrival")):
            stat = path.stat()
            previous = self.db.execute("SELECT size,modified,checked,error FROM arrivals WHERE name=?",
                                       (path.name,)).fetchone()
            if previous and previous[:2] == (stat.st_size, stat.st_mtime_ns):
                if previous[3] is None or 0 <= now - previous[2] < RETRY_SECONDS:
                    continue
            error = None
            try:
                if stat.st_size > records.MAX_ITEM:
                    raise ValueError("oversized mesh envelope")
                data = self.mesh.open(path.read_bytes(), self.peer)
                if data.startswith(ACK):
                    if len(data) != len(ACK) + 32:
                        raise ValueError("invalid delivery receipt")
                    with self.db:
                        self.db.execute("UPDATE outbound SET received=1 WHERE digest=?", (data[len(ACK):].hex(),))
                else:
                    reconciliation._apply_verified(accounts, self.paths.products_dir, [data], self.peer)
                    # Issue only after native authentication and durable local application/storage. A duplicate
                    # payload repeats the receipt if the first reply was lost in the opposite direction.
                    records._queue(self.source, self.header + ACK + hashlib.sha256(data).digest(), "3")
            except ValueError as exc:
                error = str(exc)
                if not previous or previous[3] != error:
                    print(f"refused {path.name}: {error}", file=sys.stderr, flush=True)
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO arrivals VALUES(?,?,?,?,?)",
                                (path.name, stat.st_size, stat.st_mtime_ns, now, error))

    def step(self, *, linked, now, rejoined=False):
        with closing(authored_pages.connect(self.accounts_db)) as accounts:
            self.collect(accounts)
            self.receive(accounts, now)
        if not linked:
            return
        for digest, prefix in self.db.execute(
                "SELECT digest,prefix FROM outbound WHERE received=0 AND "
                "(attempted IS NULL OR attempted<=? OR attempted>? OR ?) ORDER BY prefix,digest",
                (now - RETRY_SECONDS, now, rejoined)):
            data = (self.store / f"{prefix}-{digest}.rec").read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("outbound store digest mismatch")
            records._queue(self.source, self.header + data, prefix)
            with self.db:
                self.db.execute("UPDATE outbound SET attempted=? WHERE digest=?", (now, digest))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("state-dir", "accounts-db", "supervisor-state", "supervisor-db", "headless-lib",
                 "source-folder", "arrivals"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("peer", "nodus-instance", "link"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    paths, control = StatePaths(args.state_dir), StatePaths(args.supervisor_state)
    if not args.supervisor_db.is_file():
        parser.error("existing supervisor database required")
    with closing(Projection(paths, args.accounts_db, args.peer, args.source_folder, args.arrivals,
                            reconciliation.Mesh(args.headless_lib))) as worker:
        print("public page projection ready", flush=True)
        previously_linked = False
        last_error = None
        while True:
            try:
                with closing(sqlite3.connect(args.supervisor_db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                    db.row_factory = sqlite3.Row
                    status = nodus_service.meta(db, control, args.nodus_instance)
                linked = any(link["id"] == args.link and link["state"] == "linked" for link in status["links"])
            except (nodus_service.NodusError, sqlite3.Error, OSError) as exc:
                linked = False
                error = str(exc)
                if error != last_error:
                    print(f"link status: {error}", file=sys.stderr, flush=True)
                last_error = error
            else:
                last_error = None
            worker.step(linked=linked, rejoined=linked and not previously_linked, now=time.time())
            previously_linked = linked
            time.sleep(2)


if __name__ == "__main__":
    main()
