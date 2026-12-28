"""Central storage for the original Nodus KitPlan and RowParcel bytes."""

from contextlib import closing
import hashlib
import hmac
import http.client
import io
import os
from pathlib import Path
import re
import sqlite3
import struct
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, urlsplit
import zipfile
import zlib

from . import schema_version


ROUTE = "/api/nodus/kits"
ARCHIVE_LIMIT = 128 << 20
EXPANDED_LIMIT = 256 << 20
KEY = r"[0-9a-f]{16}"
REVISION = r"[0-9a-f]{64}"
WASM = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\.wasm"
WASM_HEADER = b"\x00asm\x01\x00\x00\x00"


class Refused(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def matches(path):
    return path == ROUTE or path.startswith(ROUTE + "/")


def _plan_index(plan):
    """Read the kit key and required parcel keys from the existing wire record."""
    pos = 0

    def take(n):
        nonlocal pos
        end = pos + n
        if end > len(plan):
            raise Refused("Truncated KitPlan")
        start, pos = pos, end
        return plan[start:end]

    def number(n=8):
        return int.from_bytes(take(n), "little")

    def blob():
        take(number())

    def count(maximum):
        n = number()
        if n > maximum:
            raise Refused("Invalid KitPlan item count")
        return range(n)

    magic = take(4)
    if magic not in (b"KIT1", b"KIT2", b"KIT3"):
        raise Refused("Expected a Nodus KitPlan")
    key = number()
    if not key:
        raise Refused("KitPlan has no key")
    blob()
    for _ in count(256):
        take(1)
        blob()
        take(4)
        if magic != b"KIT1":
            take(4)
            blob()
            take(4)
    take(12)
    required = {key}
    if magic != b"KIT1":
        rows = count(4096)
        if not rows:
            raise Refused("Carried KitPlan has no rows")
        for _ in rows:
            take(16)
            blob()
            blob()
        required = {number() for _ in count(4096)}
        for _ in count(65536):
            blob()
            take(4)
            blob()
            take(5)
            blob()
        if magic == b"KIT3":
            for _ in count(4096):
                take(8)
                blob()
    if pos != len(plan):
        raise Refused("Unexpected data after KitPlan")
    return f"{key:016x}", {f"rows/{part:016x}.parcel" for part in required}


def inspect_archive(data):
    if not data or len(data) > ARCHIVE_LIMIT:
        raise Refused("Kit archive exceeds the upload limit", 413)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            files = archive.infolist()
            names = set(archive.namelist())
            if (len(files) > 4353 or len(names) != len(files) or "plan.bin" not in names
                    or sum(item.file_size for item in files) > EXPANDED_LIMIT
                    or any(item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                           or item.flag_bits & 1 for item in files)):
                raise Refused("Invalid kit archive members or size")
            kit, required = _plan_index(memoryview(archive.read("plan.bin")))
            # A deployment can contain Wasm side modules and its compiled runtime.
            wasm = sorted(name[5:] for name in names if re.fullmatch(r"wasm/" + WASM, name))
            if names != {"plan.bin", *required, *("wasm/" + name for name in wasm)}:
                raise Refused("Archive members must match the KitPlan and named Wasm products")
            for name in required:
                payload = archive.read(name)
                digest = hmac.digest(bytes(32), payload, "sha256")
                key = int.from_bytes(digest[:8], "little") | 1
                if not payload.startswith(b"RPC1") or name != f"rows/{key:016x}.parcel":
                    raise Refused("RowParcel does not match its recorded key")
            for name in wasm:
                if not archive.read("wasm/" + name).startswith(WASM_HEADER):
                    raise Refused("A Wasm product has an invalid module header")
    except (zipfile.BadZipFile, OverflowError, OSError, RuntimeError, struct.error, zlib.error) as error:
        raise Refused("Invalid kit ZIP archive") from error
    return kit, wasm


class Registry:
    def __init__(self, path):
        self.path = path

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def init(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            schema_version.declare(db, "nodus_kits", 1)
            db.executescript("""
                CREATE TABLE IF NOT EXISTS nodus_kits (
                    revision TEXT PRIMARY KEY, kit TEXT NOT NULL, owner INTEGER NOT NULL,
                    archive BLOB NOT NULL, wasm TEXT NOT NULL, deployed INTEGER NOT NULL DEFAULT 0,
                    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS nodus_kits_key ON nodus_kits(kit, created, revision);
            """)

    @staticmethod
    def _entry(row):
        return dict(revision=row["revision"], kit=row["kit"], created=row["created"],
                    deployed=bool(row["deployed"]), wasm=row["wasm"].splitlines())

    def deposit(self, body, owner):
        kit, wasm = inspect_archive(body)
        revision = hashlib.sha256(body).hexdigest()
        with closing(self._connect()) as db, db:
            inserted = db.execute("INSERT OR IGNORE INTO nodus_kits (revision, kit, owner, archive, wasm) "
                                  "VALUES (?, ?, ?, ?, ?)", (revision, kit, owner, body, "\n".join(wasm))).rowcount
            row = self._find(db, revision)
        return self._entry(row), bool(inserted)

    def _find(self, db, revision, columns="revision, kit, owner, created, deployed, wasm"):
        row = db.execute(f"SELECT {columns} FROM nodus_kits WHERE revision = ?", (revision,)).fetchone()
        if row is None:
            raise Refused("Kit revision was not found", 404)
        return row

    def find(self, revision):
        with closing(self._connect()) as db:
            return self._entry(self._find(db, revision))

    def list(self, kit):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT revision, kit, created, deployed, wasm FROM nodus_kits WHERE (? IS NULL OR kit = ?) "
                              "ORDER BY rowid DESC LIMIT 100", (kit, kit))
            return [self._entry(row) for row in rows]

    def archive(self, revision):
        with closing(self._connect()) as db:
            return self._find(db, revision, "archive")["archive"]

    def deploy(self, revision, principal, host=None):
        with closing(self._connect()) as db, db:
            row = self._find(db, revision)
            if row["owner"] != principal.user_id and principal.role != "admin":
                raise Refused("Only the kit publisher or a Meowdoku admin can deploy it", 403)
            if not row["wasm"]:
                raise Refused("The kit has no Wasm products", 409)
            if host:
                host.project(revision, row["wasm"].splitlines(), self._find(db, revision, "archive")["archive"])
            db.execute("UPDATE nodus_kits SET deployed = 1 WHERE revision = ?", (revision,))
            return self._entry(self._find(db, revision))

    def wasm(self, revision, name, host=None):
        with closing(self._connect()) as db:
            row = self._find(db, revision, "deployed, wasm")
            if not row["deployed"] or name not in row["wasm"].splitlines():
                raise Refused("Wasm product was not deployed", 404)
            if host:
                return host.fetch(revision, name)
            body = self._find(db, revision, "archive")["archive"]
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            return archive.read("wasm/" + name)


class RowHost:
    """Project approved Wasm products for the existing loopback GraphPage row."""

    def __init__(self, root, port):
        self.root, self.port = Path(root).resolve(), port

    @classmethod
    def configured(cls):
        root = os.environ.get("NODUS_KIT_HTTP_ROOT")
        port = os.environ.get("MEOWDOKU_KIT_HTTP_PORT")
        if not root and not port:
            return None
        if not root or not port or not re.fullmatch(r"[0-9]{1,5}", port) or not 1 <= int(port) <= 65535:
            raise Refused("The kit HTTP row is not configured", 503)
        return cls(root, int(port))

    def project(self, revision, products, data):
        folder = self.root / revision
        folder.mkdir(parents=True, exist_ok=True)
        if folder.resolve().parent != self.root:
            raise Refused("Invalid kit deployment directory", 503)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for name in products:
                temp = None
                digest = hashlib.sha256()
                try:
                    with archive.open("wasm/" + name) as stream, NamedTemporaryFile(dir=folder, delete=False) as out:
                        temp = Path(out.name)
                        while chunk := stream.read(1 << 20):
                            out.write(chunk)
                            digest.update(chunk)
                    os.replace(temp, folder / name)
                finally:
                    if temp is not None:
                        temp.unlink(missing_ok=True)
                if hashlib.sha256(self.fetch(revision, name)).digest() != digest.digest():
                    raise Refused("The kit HTTP row served the wrong Wasm product", 502)

    def fetch(self, revision, name):
        with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)) as conn:
            conn.request("GET", f"/kit-wasm/{revision}/{name}")
            with conn.getresponse() as response:
                size = response.getheader("Content-Length", "")
                if (response.status != 200 or response.getheader("Content-Type") != "application/wasm"
                        or not re.fullmatch(r"[0-9]{1,10}", size) or not 8 <= int(size) <= ARCHIVE_LIMIT):
                    raise Refused("The kit HTTP row could not serve this product", 503)
                asset = response.read(int(size))
                if len(asset) != int(size) or not asset.startswith(WASM_HEADER):
                    raise Refused("The kit HTTP row returned an invalid Wasm product", 502)
                return asset


def route(handler, sessions, path, method):
    try:
        wasm = re.fullmatch(ROUTE + rf"/({REVISION})/wasm/({WASM})", path)
        if not handler._is_secure():
            raise Refused("HTTPS required", 403)
        principal = handler._principal()
        if principal.user_id is None:
            raise Refused("Sign in to access Nodus kits", 401)
        if principal.role not in (("service", "admin", "operator", "dev", "member") if wasm else ("service", "admin")):
            raise Refused("This needs a Meowdoku service account", 403)
        if method == "POST" and getattr(handler, "_token_account", None) is None:
            raise Refused("Use a Meowdoku bearer session to publish a kit", 401)
        registry = Registry(Path(sessions.accounts_db).with_name("nodus-kits.db"))
        registry.init()
        if method == "GET" and path == ROUTE:
            query = parse_qs(urlsplit(handler.path).query)
            kit = query.get("kit", [None])[0]
            if kit is not None and not re.fullmatch(KEY, kit):
                raise Refused("Invalid kit key")
            return handler._json({"kits": registry.list(kit)})
        if method == "POST" and path == ROUTE:
            if handler.headers.get_content_type() != "application/zip":
                raise Refused("Use application/zip", 415)
            sizes = handler.headers.get_all("Content-Length", [])
            if len(sizes) != 1 or not re.fullmatch(r"[0-9]{1,10}", sizes[0]):
                raise Refused("Content-Length required", 411)
            size = int(sizes[0])
            if not 0 < size <= ARCHIVE_LIMIT:
                raise Refused("Kit archive exceeds the upload limit", 413)
            body = handler.rfile.read(size)
            if len(body) != size:
                raise Refused("Incomplete kit upload")
            entry, created = registry.deposit(body, principal.user_id)
            return handler._json(entry, 201 if created else 200)
        if method == "POST" and (match := re.fullmatch(ROUTE + rf"/({REVISION})/deploy", path)):
            return handler._json(registry.deploy(match[1], principal, RowHost.configured()))
        if method == "GET" and (match := re.fullmatch(ROUTE + rf"/({REVISION})", path)):
            return handler._json(registry.find(match[1]))
        if method == "GET" and (match := re.fullmatch(ROUTE + rf"/({REVISION})/archive", path)):
            return _asset(handler, registry.archive(match[1]), "application/zip")
        if method == "GET" and wasm:
            return _asset(handler, registry.wasm(wasm[1], wasm[2], RowHost.configured()), "application/wasm")
        raise Refused("Kit route was not found", 404)
    except Refused as error:
        return handler._json({"error": str(error)}, error.status)
    except (sqlite3.Error, OSError, http.client.HTTPException, schema_version.SchemaVersionError):
        return handler._json({"error": "Kit storage is unavailable"}, 503)


def _asset(handler, data, content_type):
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "private, no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Cross-Origin-Resource-Policy", "same-origin")
    handler.end_headers()
    handler.wfile.write(data)
