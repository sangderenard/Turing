"""Move public immutable bake bytes between the application and native Nodus file rows.

export sends the committed bakes from a read-only Accounts database to a dedicated
nodus.file.read folder. Each item is an opaque U8 record. An operator can rerun
export after a partition. inspect verifies the complete products among a single
writer's nodus.file.write arrivals, without relying on arrival names or order.
Only the native mesh can attest which writer supplied a stream. Inspection alone
does not authorize publication, grant account ownership, or update Accounts.
"""
import argparse
from contextlib import closing
import hashlib
import json
import os
import re
from pathlib import Path
import sqlite3
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from meowdoku import authored_pages, state_broadcast

BLOB = b"speaktome.page-bake.chunk.v1\n"
MANIFEST = b"speaktome.page-bake.manifest.v1\n"
# nodus.file.read's default largest_ and the Nodus link bulk item limit.
MAX_ITEM = 256 << 20


def source_ref(page_id):
    """Stable stream reference; the private dev page's actual URL never travels in a release."""
    return hashlib.sha256(b"speaktome.page-source.v1\0" + bytes.fromhex(page_id)).hexdigest()


def _queue(folder, record, prefix):
    digest = hashlib.sha256(record).hexdigest()
    target = folder / f"{prefix}-{digest}.rec"
    # The native row ignores a hidden name and moves a complete visible file into sent/.
    staging = tempfile.NamedTemporaryFile(dir=folder, prefix=".page-", delete=False)
    try:
        with staging:
            staging.write(record)
        os.replace(staging.name, target)
    finally:
        Path(staging.name).unlink(missing_ok=True)
    return digest


def export(db_path, folder, page_id=None):
    if page_id is not None and not authored_pages.PAGE_ID.fullmatch(page_id):
        raise ValueError("invalid release id")
    folder = Path(folder).resolve(strict=True)
    query = """SELECT p.id,p.source_page_id,p.title,p.description,p.kind,p.created_at,p.updated_at,
                      p.bundle_route,p.bundle_inventory,u.username AS author
               FROM authored_pages p JOIN users u ON p.owner_id=u.id
               WHERE p.stage='release' AND p.source_page_id IS NOT NULL"""
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        rows = db.execute(query + (" AND p.id=?" if page_id else "") + " ORDER BY p.id",
                          (page_id,) if page_id else ())
        receipts = []
        for row in rows:
            page = dict(row)
            page["source_ref"] = source_ref(page.pop("source_page_id"))
            inventory = page.pop("bundle_inventory")
            paths = sorted(json.loads(inventory)) if page["kind"] == "bundle" else ["index.html"]
            page.update(authored_pages.descriptor(db, page["id"], site="release"))
            assets = {}
            for path in paths:
                # The same release gate and registered size/digest checks as GET /p/<id>/<path>.
                data, mime = authored_pages.read(db, page["id"], site="release", path=path)
                chunk_bytes = state_broadcast.CHUNK_BYTES
                records = [_queue(folder, BLOB + data[i:i + chunk_bytes], "0")
                           for i in range(0, len(data), chunk_bytes)]
                assets[path] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                                "content_type": mime, "records": records}
            page["assets"] = assets
            record = MANIFEST + json.dumps(page, sort_keys=True, separators=(",", ":")).encode()
            if len(record) > MAX_ITEM:
                raise ValueError("release inventory exceeds the Nodus bulk record limit")
            receipts.append({"id": page["id"], "manifest_sha256": _queue(folder, record, "1")})
        if page_id and not receipts:
            raise ValueError("no immutable public bake with that id")
        return receipts


def inspect(arrivals):
    """Report byte completeness only. Released bytes never supply a peer or an Accounts identity."""
    paths = list(arrivals)
    manifests = {}
    wanted = set()
    for path in paths:
        with path.open("rb") as handle:
            if handle.read(len(MANIFEST)) != MANIFEST:
                continue
            if path.stat().st_size > MAX_ITEM:
                raise ValueError("oversized manifest record")
            page = json.load(handle)
        if not isinstance(page, dict) or not authored_pages.PAGE_ID.fullmatch(str(page.get("id", ""))):
            raise ValueError("invalid release manifest")
        if not isinstance(page.get("assets"), dict) or "index.html" not in page["assets"]:
            raise ValueError("missing public asset inventory")
        for asset in page["assets"].values():
            if (not isinstance(asset, dict) or not isinstance(asset.get("records"), list)
                    or type(asset.get("bytes")) is not int or asset["bytes"] < 0
                    or not isinstance(asset.get("sha256"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", asset["sha256"])):
                raise ValueError("invalid chunk inventory")
            for digest in asset["records"]:
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError("invalid chunk digest")
                wanted.add(digest)
        old = manifests.setdefault(page["id"], page)
        if old != page:
            raise ValueError(f"two different manifests claim release {page['id']}")
    found = state_broadcast.match_record_files(paths, wanted)
    results = []
    for page_id, page in sorted(manifests.items()):
        missing = set()
        for asset in page["assets"].values():
            missing.update(set(asset["records"]) - found.keys())
            if missing:
                continue
            digest = hashlib.sha256()
            size = 0
            for key in asset["records"]:
                with found[key].open("rb") as handle:
                    if handle.read(len(BLOB)) != BLOB:
                        raise ValueError("expected a public content record")
                    while block := handle.read(1 << 20):
                        size += len(block)
                        digest.update(block)
            if digest.hexdigest() != asset["sha256"] or size != asset["bytes"]:
                raise ValueError(f"{page_id}: asset digest or size mismatch")
        results.append({"id": page_id, "complete": not missing, "missing_records": sorted(missing)})
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    send = modes.add_parser("export")
    send.add_argument("--accounts-db", type=Path, required=True)
    send.add_argument("--source-folder", type=Path, required=True)
    send.add_argument("--page-id")
    receive = modes.add_parser("inspect")
    receive.add_argument("--arrival-folder", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "export":
        print(json.dumps(export(args.accounts_db, args.source_folder, args.page_id)))
        return 0
    if not args.arrival_folder.is_dir():
        parser.error("arrival folder does not exist")
    receipts = inspect(args.arrival_folder.glob("*.arrival"))
    print(json.dumps(receipts))
    return 0 if receipts and all(item["complete"] for item in receipts) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, sqlite3.Error, authored_pages.PageError) as error:
        sys.exit(str(error))
