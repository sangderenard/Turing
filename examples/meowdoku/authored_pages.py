"""Account-owned published pages shared by the stable and development hosts.

The Accounts database is the common identity and publication authority. Uploaded
pages are retained as bounded public copies in that database. Compiler bundles
remain in the measured account workspace that produced them; only a trusted
builder may register one. Neither an HTTP body nor a browser path names a host
file. A release marker controls both feed membership and direct reads.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
from pathlib import Path
import re
import sqlite3
import stat
import time
import uuid

from meowdoku import access, account_content, page_abi, publication_reconciliation, schema_version

SCHEMA_VERSION = 3
PAGE_ID = re.compile(r"[0-9a-f]{32}\Z")
BUNDLE_URL = re.compile(r"/site/programs/([a-z0-9][a-z0-9-]{0,63})/versions/([A-Za-z0-9._-]{1,80})/(.+)\Z")
MAX_UPLOAD = 512 * 1024
MAX_PAGES_PER_AUTHOR = 32
MAX_AUTHOR_UPLOAD = 4 * 1024 * 1024
STAGES = frozenset(("dev", "release"))


class PageError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def connect(path):
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    schema_version.declare(db, "authored_pages", SCHEMA_VERSION)
    db.execute("""CREATE TABLE IF NOT EXISTS authored_pages (
        id TEXT PRIMARY KEY, owner_id INTEGER NOT NULL REFERENCES users(id),
        title TEXT NOT NULL, description TEXT NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ('upload','bundle')),
        stage TEXT NOT NULL CHECK(stage IN ('dev','release')),
        content BLOB, content_type TEXT,
        workspace_id TEXT, bundle_root TEXT, bundle_route TEXT, bundle_inventory TEXT,
        created_at REAL NOT NULL, updated_at REAL NOT NULL, page_contract TEXT,
        source_page_id TEXT REFERENCES authored_pages(id),
        CHECK((kind='upload')=(content IS NOT NULL)),
        CHECK((kind='bundle')=(bundle_root IS NOT NULL)),
        CHECK((kind='bundle')=(bundle_route IS NOT NULL)))""")
    if "page_contract" not in {row[1] for row in db.execute("PRAGMA table_info(authored_pages)")}:
        db.execute("ALTER TABLE authored_pages ADD COLUMN page_contract TEXT")
    if "source_page_id" not in {row[1] for row in db.execute("PRAGMA table_info(authored_pages)")}:
        db.execute("ALTER TABLE authored_pages ADD COLUMN source_page_id TEXT REFERENCES authored_pages(id)")
    db.execute("CREATE INDEX IF NOT EXISTS authored_pages_feed ON authored_pages(stage,updated_at DESC,id DESC)")
    db.execute("CREATE INDEX IF NOT EXISTS authored_pages_owner ON authored_pages(owner_id,updated_at DESC,id DESC)")
    # V1 used uniqueness at the bundle path; baking needs one dev and one
    # release record for that same sealed version.
    old_unique = {row[1] for row in db.execute("PRAGMA index_list(authored_pages)") if row[2]}
    for name in ("authored_pages_bundle", "authored_pages_bundle_route"):
        if name in old_unique:
            db.execute(f"DROP INDEX {name}")
    db.execute("CREATE INDEX IF NOT EXISTS authored_pages_bundle ON authored_pages(bundle_root) WHERE bundle_root IS NOT NULL")
    db.execute("CREATE INDEX IF NOT EXISTS authored_pages_bundle_route ON authored_pages(bundle_route) WHERE bundle_route IS NOT NULL")
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS authored_pages_bake ON authored_pages(source_page_id) WHERE source_page_id IS NOT NULL")
    publication_reconciliation.declare(db)
    account_content.prepare(db)
    db.commit()
    return db


def _owner(db, actor):
    if type(actor) is not int or actor <= 0 or db.execute("SELECT 1 FROM users WHERE id=?", (actor,)).fetchone() is None:
        raise PageError("sign in to publish a page", 401)


def _apply_creator_default(db, page_id, owner):
    default = account_content.policy(db, "authored_page_default", str(owner))
    if default["visibility"] != "personal":
        account_content.set_access(db, "authored_page", page_id, owner, owner,
                                   {"visibility": default["visibility"], "group_id": default["group_id"],
                                    "expected_revision": 0, "sign_off": False})


def sharing(db, actor, page_id=None, *, body=None):
    """Read or change an owner's development-post audience or their future-post default."""
    _owner(db, actor)
    kind, key = "authored_page_default", str(actor)
    if body is not None:
        db.execute("BEGIN IMMEDIATE")
    try:
        if page_id is not None:
            row = db.execute("SELECT owner_id,stage FROM authored_pages WHERE id=?", (page_id,)).fetchone()
            if not row or row["owner_id"] != actor or row["stage"] != "dev":
                raise PageError("development post not found", 404)
            kind, key = "authored_page", page_id
        if body is None:
            return account_content.policy(db, kind, key)
        policy = account_content.set_access(db, kind, key, actor, actor, body)
        db.commit()
        return policy
    except BaseException:
        if body is not None:
            db.rollback()
        raise


def _may_read_post(db, page_id, owner, actor, caps):
    if actor == owner:
        return True
    if actor is None:
        return False
    before = db.row_factory
    db.row_factory = sqlite3.Row
    try:
        # Comments may be the first caller after an upgrade of a private-only database.
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='account_content_access'").fetchone():
            return False
        return account_content.can_read(db, "authored_page", page_id, owner, actor, caps=caps)
    finally:
        db.row_factory = before


def _metadata(title, description):
    if not isinstance(title, str) or not 1 <= len(title.strip()) <= 120 or "\x00" in title:
        raise PageError("title must contain 1–120 characters")
    if not isinstance(description, str) or len(description) > 500 or "\x00" in description:
        raise PageError("description must contain at most 500 characters")
    return title.strip(), description.strip()


def _counts(db, actor):
    return db.execute("SELECT COUNT(*),COALESCE(SUM(LENGTH(content)),0) FROM authored_pages WHERE owner_id=?", (actor,)).fetchone()


def upload(db, actor, *, title, description, content, content_type, page_contract=None):
    """Explicit public copy; encrypted private files never enter this API."""
    _owner(db, actor)
    title, description = _metadata(title, description)
    if content_type not in ("text/html", "text/plain") or type(content) is not bytes or not 1 <= len(content) <= MAX_UPLOAD:
        raise PageError("page must be HTML or plain text, at most 512 KiB", 413)
    try:
        content.decode("utf-8", "strict")
    except UnicodeDecodeError:
        raise PageError("page must be UTF-8") from None
    try:
        contract = page_abi.validate(page_contract, {}) if page_contract is not None else None
    except page_abi.PageABIError as error:
        raise PageError(str(error)) from error
    db.execute("BEGIN IMMEDIATE")
    try:
        count, used = _counts(db, actor)
        if count >= MAX_PAGES_PER_AUTHOR or used + len(content) > MAX_AUTHOR_UPLOAD:
            raise PageError("page publication quota reached", 429)
        page_id, now = uuid.uuid4().hex, time.time()
        db.execute("INSERT INTO authored_pages VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (page_id, actor, title, description, "upload", "dev", content, content_type,
                    None, None, None, None, now, now,
                    json.dumps(contract, separators=(",", ":")) if contract else None, None))
        _apply_creator_default(db, page_id, actor)
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return {"id": page_id, "stage": "dev", "kind": "upload"}


def _bundle_inventory(directory):
    supplied = Path(directory).absolute()
    root = supplied.resolve(strict=True)
    if supplied != root or not root.is_dir() or root.is_symlink():
        raise PageError("bundle directory unavailable")
    manifest = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("schema") != "turing-program-bundle-v1"
            or not isinstance(manifest.get("page"), dict) or manifest["page"].get("path") != "index.html"):
        raise PageError("expected a completed Turing site bundle")
    inventory = {}
    if not isinstance(manifest.get("artifacts"), list):
        raise PageError("invalid bundle inventory")
    for item in manifest["artifacts"]:
        if not isinstance(item, dict):
            raise PageError("invalid bundle inventory")
        path, digest, size = item.get("path"), item.get("sha256"), item.get("bytes")
        if (not isinstance(path, str) or not 1 <= len(path) <= 240 or path.startswith("/")
                or any(part in ("", ".", "..") or part.endswith((" ", "."))
                       or any(ord(char) < 32 or char in '\\:<>"|?*' for char in part)
                       or part.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
                       or part.casefold() == ".git" for part in path.split("/"))
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or type(size) is not int or size < 0 or path in inventory):
            raise PageError("invalid bundle inventory")
        candidate = root.joinpath(*path.split("/"))
        if candidate.resolve() != candidate or not candidate.is_file() or candidate.is_symlink():
            raise PageError("bundle contains redirected files")
        info = candidate.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size:
            raise PageError("bundle inventory does not match files")
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != digest:
            raise PageError("bundle inventory does not match files")
        inventory[path] = (size, digest)
    if "index.html" not in inventory:
        raise PageError("bundle has no page")
    if root.parent.name != "versions" or root.parent.parent.parent.name != "programs" or root.parent.parent.parent.parent.name != "site":
        raise PageError("bundle has no Turing site route")
    slug, version = root.parent.parent.name, root.name
    route = f"/site/programs/{slug}/versions/{version}/"
    if not BUNDLE_URL.fullmatch(route + "index.html") or manifest["page"].get("url") != route + "index.html":
        raise PageError("bundle page route does not match its immutable directory")
    return root, route, inventory, manifest


def register_bundle(db, actor, workspace_id, directory):
    """Trusted builder entry: bind a completed bundle to its measured workspace owner.

    The HTTP layer does not expose this function. The caller must have finished
    the site_bundle build in the existing account workspace and reconciled its
    measured usage before registration.
    """
    _owner(db, actor)
    row = db.execute("SELECT w.owner_id,w.state,w.measured_bytes,v.root FROM workspace_leases w JOIN workspace_volumes v USING(volume_id) WHERE w.workspace_id=?", (workspace_id,)).fetchone()
    if row is None or row["owner_id"] != actor or row["state"] != "active":
        raise PageError("owned active workspace required", 404)
    base = Path(row["root"]).resolve(strict=True)
    root, route, inventory, manifest = _bundle_inventory(directory)
    if not root.is_relative_to(base / workspace_id):
        raise PageError("bundle must be inside the account workspace")
    if row["measured_bytes"] < sum(size for size, _ in inventory.values()) + (root / "bundle.json").stat().st_size:
        raise PageError("bundle bytes have not been measured in the account workspace")
    title = str(manifest.get("program", {}).get("title", ""))
    title, description = _metadata(title, "")
    try:
        contract = page_abi.from_manifest(manifest, inventory)
    except page_abi.PageABIError as error:
        raise PageError(str(error)) from error
    db.execute("BEGIN IMMEDIATE")
    try:
        previous = db.execute("SELECT id,stage,owner_id,bundle_inventory,page_contract FROM authored_pages WHERE bundle_root=? AND source_page_id IS NULL", (str(root),)).fetchone()
        if previous is not None:
            if previous["owner_id"] != actor:
                raise PageError("bundle already belongs to another author", 409)
            sealed_inventory = {key: tuple(item) for key, item in json.loads(previous["bundle_inventory"]).items()}
            sealed_contract = json.loads(previous["page_contract"]) if previous["page_contract"] else None
            if inventory != sealed_inventory or contract != sealed_contract:
                raise PageError("bundle changed since registration", 409)
            db.commit()
            return {"id": previous["id"], "stage": previous["stage"], "kind": "bundle"}
        if db.execute("SELECT 1 FROM authored_pages WHERE bundle_route=? AND source_page_id IS NULL", (route,)).fetchone():
            raise PageError("bundle route already belongs to another page; use an account-specific slug", 409)
        if _counts(db, actor)[0] >= MAX_PAGES_PER_AUTHOR:
            raise PageError("page publication quota reached", 429)
        page_id, now = uuid.uuid4().hex, time.time()
        db.execute("INSERT INTO authored_pages VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (page_id, actor, title, description, "bundle", "dev", None, None,
                    workspace_id, str(root), route, json.dumps(inventory, separators=(",", ":")), now, now,
                    json.dumps(contract, separators=(",", ":")) if contract else None, None))
        _apply_creator_default(db, page_id, actor)
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return {"id": page_id, "stage": "dev", "kind": "bundle"}


def stage(db, actor, page_id, value):
    _owner(db, actor)
    if not isinstance(page_id, str) or not PAGE_ID.fullmatch(page_id) or value not in STAGES:
        raise PageError("invalid page or stage")
    fields = "owner_id,kind,stage,updated_at,bundle_root,bundle_route,bundle_inventory,workspace_id,page_contract,source_page_id"
    row = db.execute(f"SELECT {fields} FROM authored_pages WHERE id=?", (page_id,)).fetchone()
    if row is None or row["owner_id"] != actor:
        raise PageError("page not found", 404)
    if row["source_page_id"] is not None:
        raise PageError("baked releases are immutable", 409)
    if value == "release" and row["kind"] == "bundle":
        try:
            root, route, inventory, manifest = _bundle_inventory(row["bundle_root"])
        except (PageError, OSError, ValueError, json.JSONDecodeError):
            raise PageError("bundle changed since registration", 409) from None
        stored = {key: tuple(item) for key, item in json.loads(row["bundle_inventory"]).items()}
        try:
            contract = page_abi.from_manifest(manifest, inventory)
        except page_abi.PageABIError:
            raise PageError("bundle contract changed since registration", 409) from None
        sealed = json.dumps(contract, separators=(",", ":")) if contract else None
        if (str(root) != row["bundle_root"] or route != row["bundle_route"] or inventory != stored or
                sealed != row["page_contract"]):
            raise PageError("bundle changed since registration", 409)
    db.execute("BEGIN IMMEDIATE")
    try:
        current = db.execute(f"SELECT {fields} FROM authored_pages WHERE id=?", (page_id,)).fetchone()
        if current is None or tuple(current) != tuple(row):
            raise PageError("page changed; refresh before retrying", 409)
        if value == "release" and row["kind"] == "bundle":
            held = db.execute("SELECT state FROM workspace_leases WHERE workspace_id=? AND owner_id=?",
                              (row["workspace_id"], actor)).fetchone()
            if held is None or held["state"] != "active":
                raise PageError("bundle workspace is unavailable", 409)
        db.execute("UPDATE authored_pages SET stage=?,updated_at=? WHERE id=?", (value, time.time(), page_id))
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return {"id": page_id, "stage": value}


def bake(db, actor, page_id):
    """Seal a dev page as a distinct public record, retaining its dev source."""
    _owner(db, actor)
    if not isinstance(page_id, str) or not PAGE_ID.fullmatch(page_id):
        raise PageError("page not found", 404)
    row = db.execute("SELECT * FROM authored_pages WHERE id=? AND owner_id=?", (page_id, actor)).fetchone()
    if row is None or row["stage"] != "dev" or row["source_page_id"] is not None:
        raise PageError("dev page not found", 404)
    if row["kind"] == "bundle":
        try:
            root, route, inventory, manifest = _bundle_inventory(row["bundle_root"])
            contract = page_abi.from_manifest(manifest, inventory)
            sealed = json.dumps(contract, separators=(",", ":")) if contract else None
            stored = {key: tuple(item) for key, item in json.loads(row["bundle_inventory"]).items()}
        except (PageError, OSError, ValueError, TypeError):
            raise PageError("bundle changed since registration", 409) from None
        if (str(root) != row["bundle_root"] or route != row["bundle_route"] or
                inventory != stored or sealed != row["page_contract"]):
            raise PageError("bundle changed since registration", 409)
    db.execute("BEGIN IMMEDIATE")
    try:
        current = db.execute("SELECT * FROM authored_pages WHERE id=?", (page_id,)).fetchone()
        if current is None or tuple(current) != tuple(row):
            raise PageError("page changed; refresh before retrying", 409)
        previous = db.execute("SELECT id FROM authored_pages WHERE source_page_id=?", (page_id,)).fetchone()
        if previous is not None:
            db.commit()
            return {"id": previous["id"], "stage": "release", "source_page_id": page_id}
        if _counts(db, actor)[0] >= MAX_PAGES_PER_AUTHOR:
            raise PageError("page publication quota reached", 429)
        if row["kind"] == "bundle":
            held = db.execute("SELECT state FROM workspace_leases WHERE workspace_id=? AND owner_id=?",
                              (row["workspace_id"], actor)).fetchone()
            if held is None or held["state"] != "active":
                raise PageError("bundle workspace is unavailable", 409)
        if row["kind"] == "upload" and _counts(db, actor)[1] + len(row["content"]) > MAX_AUTHOR_UPLOAD:
            raise PageError("page publication quota reached", 429)
        result_id, now = uuid.uuid4().hex, time.time()
        db.execute("INSERT INTO authored_pages VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (result_id, actor, row["title"], row["description"], row["kind"], "release",
                    row["content"], row["content_type"], row["workspace_id"], row["bundle_root"],
                    row["bundle_route"], row["bundle_inventory"], now, now, row["page_contract"], page_id))
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return {"id": result_id, "stage": "release", "source_page_id": page_id}


def listing(db, *, site, actor=None, author=None, mine=False, shared=False, caps=(), limit=50):
    if site not in STAGES or type(limit) is not int or not 1 <= limit <= 100:
        raise PageError("invalid feed request")
    where, args = [], []
    if shared:
        _owner(db, actor)
        if mine:
            raise PageError("choose mine or shared")
        where.extend(["p.stage='dev'", "p.owner_id!=?", "EXISTS (SELECT 1 FROM account_content_access a "
                      "WHERE a.content_kind='authored_page' AND a.content_key=p.id AND a.visibility!='personal')"])
        args.append(actor)
    elif mine:
        _owner(db, actor)
        where.append("p.owner_id=?")
        args.append(actor)
    elif site == "release":
        where.append("p.stage='release'")
    else:
        where.append("(p.stage='release' OR p.owner_id=?)")
        args.append(actor or -1)
    if author is not None:
        where.append("u.username=? COLLATE NOCASE")
        args.append(author)
    rows = db.execute("SELECT p.owner_id,p.id,p.title,p.description,p.kind,p.stage,p.page_contract,p.source_page_id,p.created_at,p.updated_at,u.username AS author "
                      "FROM authored_pages p JOIN users u ON u.id=p.owner_id WHERE " + " AND ".join(where) +
                      " ORDER BY p.updated_at DESC,p.id DESC", args)
    pages = []
    for row in rows:
        if shared and not _may_read_post(db, row["id"], row["owner_id"], actor, caps):
            continue
        page = dict(row)
        if page.pop("owner_id") != actor:
            page.pop("source_page_id", None)
        if row["stage"] == "dev":
            page["development_view"] = "/p/" + page["id"] + "/?view=development"
        pages.append(page)
        if len(pages) == limit:
            break
    for page in pages:
        page["page_contract"] = json.loads(page["page_contract"]) if page["page_contract"] else None
    if not mine and not shared:
        pages.extend(publication_reconciliation.public_feed(db, author, limit))
        pages.sort(key=lambda p: (p["updated_at"], p["id"]), reverse=True)
    return pages[:limit]


def read(db, page_id, *, site, actor=None, path="index.html"):
    data, media_type, _stage = read_asset(db, page_id, site=site, actor=actor, path=path)
    return data, media_type


def read_asset(db, page_id, *, site, actor=None, path="index.html"):
    if not isinstance(page_id, str) or not PAGE_ID.fullmatch(page_id):
        raise PageError("page not found", 404)
    row = db.execute("SELECT p.*,u.username AS author FROM authored_pages p JOIN users u ON u.id=p.owner_id WHERE p.id=?", (page_id,)).fetchone()
    if row is None:
        replica = publication_reconciliation.release(db, page_id)
        if replica:
            data, media_type = publication_reconciliation.asset(replica, path)
            return data, media_type, "release"
    if row is None or (site == "release" and row["stage"] != "release") or (site == "dev" and row["stage"] != "release" and row["owner_id"] != actor):
        raise PageError("page not found", 404)
    if row["kind"] == "upload":
        if path != "index.html":
            raise PageError("page asset not found", 404)
        return bytes(row["content"]), row["content_type"] + "; charset=utf-8", row["stage"]
    inventory = json.loads(row["bundle_inventory"])
    if path not in inventory or not isinstance(path, str) or "\\" in path:
        raise PageError("page asset not found", 404)
    root = Path(row["bundle_root"])
    target = root.joinpath(*path.split("/"))
    try:
        if target.resolve(strict=True) != target or not target.is_file() or target.is_symlink():
            raise PageError("page asset unavailable", 503)
        data = target.read_bytes()
    except OSError:
        raise PageError("page asset unavailable", 503) from None
    size, digest = inventory[path]
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise PageError("page asset unavailable", 503)
    import mimetypes
    return data, mimetypes.guess_type(path)[0] or "application/octet-stream", row["stage"]


def product_origin(configured, request_host, *, site_origin=None):
    """Return the operator's distinct HTTPS product origin for this request."""
    if not configured:
        return None
    # Accept a DNS host, optionally a port. Never interpolate arbitrary URL or header text into CSP.
    match = re.fullmatch(r"https://([A-Za-z0-9.-]+)(?::([0-9]{1,5}))?/?", configured)
    if not match or not request_host:
        raise PageError("invalid product origin configuration", 503)
    host, port = match.groups()
    if (not all(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
                for label in host.split(".")) or (port and not 1 <= int(port) <= 65535)):
        raise PageError("invalid product origin configuration", 503)
    from urllib.parse import urlsplit
    if access.host_is_ip(host) or (site_origin and host.lower() == urlsplit(site_origin).hostname):
        raise PageError("a separate product hostname is required", 503)
    if host.lower() == access.host_name(request_host):
        return None
    return "https://" + host.lower() + (":" + port if port else "")


FRAME_HOST = (Path(__file__).parent / "web" / "product-frame-host.js").read_text(encoding="utf-8")
FRAME_HOST_HASH = base64.b64encode(hashlib.sha256(FRAME_HOST.encode("utf-8")).digest()).decode("ascii")


def _product_frame(title, url, origin, *, declared, fit="viewport"):
    attributes = f' data-product-origin="{origin}" data-fit="{fit}"' if declared else ""
    script = "<script>" + FRAME_HOST + "</script>" if declared else ""
    return (f'<iframe title="{title}" src="{url}" sandbox="allow-scripts allow-pointer-lock" '
            f'referrerpolicy="no-referrer" allowfullscreen{attributes}></iframe>' + script)


def _public_record(db, page_id, origin):
    if not origin:
        raise PageError("separate product origin is unavailable", 503)
    row = db.execute("SELECT title,page_contract,kind,bundle_inventory FROM authored_pages WHERE id=? AND stage='release'",
                     (page_id,)).fetchone()
    if not row:
        replica = publication_reconciliation.release(db, page_id)
        if replica:
            row = replica[1]
    if not row or not PAGE_ID.fullmatch(page_id):
        raise PageError("page not found", 404)
    return row


def release_file_index(db, page_id, origin):
    """Use only the sealed local or signed replicated inventory for the requested public release."""
    from urllib.parse import quote
    row = _public_record(db, page_id, origin)
    if row["kind"] != "bundle":
        raise PageError("no published bundle files", 404)
    if "bundle_inventory" in row.keys():
        files = json.loads(row["bundle_inventory"])
    else:
        files = {path: (info["bytes"], info["sha256"]) for path, info in row["assets"].items()}
    items = []
    for path, (size, digest) in sorted(files.items()):
        url = origin + "/p/" + page_id + "/" + quote(path, safe="/") + "?download=1"
        items.append(f'<li><a href="{url}" rel="noreferrer">{html.escape(path)}</a> · {size:,} bytes '
                     f'<small><code>{html.escape(digest)}</code></small></li>')
    title = html.escape(row["title"])
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{title} files</title>'
            '<style>body{font:1rem/1.5 system-ui;max-width:75rem;margin:1rem auto;padding:0 1rem}'
            'li{margin:.65rem 0;overflow-wrap:anywhere}small{display:block}</style>'
            f'<main><h1>{title} files</h1><a href="?view=product">Open product</a><ul>'
            + "".join(items) + "</ul></main></html>").encode()


def release_product_shell(db, page_id, origin):
    """The site's isolated public product frame."""
    row = _public_record(db, page_id, origin)
    files_link = '<a href="?view=files">Product files</a>' if row["kind"] == "bundle" else ""
    title = html.escape(row["title"], quote=True)
    url = origin + "/p/" + page_id + "/"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
body{{margin:0;font:1rem system-ui;color:CanvasText;background:Canvas;color-scheme:light dark}}
main{{display:flex;flex-direction:column;height:100vh;height:100dvh}}
header{{display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.65rem 1rem}}
h1{{font-size:1.125rem;margin:0;overflow-wrap:anywhere}}a{{flex:none}}
iframe{{display:block;flex:1;width:100%;border:0}}
</style></head><body><main><header><h1>{title}</h1>
{files_link}<a href="{url}" rel="noreferrer">Open full page</a></header>
{_product_frame(title, url, origin, declared=row["page_contract"] is not None)}
</main></body></html>""".encode("utf-8")


def descriptor(db, page_id, *, site, actor=None, caps=()):
    """Return the exact sealed descriptor through the same visibility gate as the page."""
    if not isinstance(page_id, str) or not PAGE_ID.fullmatch(page_id):
        raise PageError("page not found", 404)
    row = db.execute("SELECT owner_id,stage,page_contract FROM authored_pages WHERE id=?", (page_id,)).fetchone()
    if row is None:
        replica = publication_reconciliation.release(db, page_id)
        if replica:
            return {"id": page_id, "page_contract": replica[1]["page_contract"], "writer": replica[0]}
    if row is None or (row["stage"] != "release" and not _may_read_post(db, page_id, row["owner_id"], actor, caps)):
        raise PageError("page not found", 404)
    return {"id": page_id, "page_contract": json.loads(row["page_contract"]) if row["page_contract"] else None}


def development_view(db, page_id, actor, caps, *, origin=None):
    from meowdoku import dev_page_projects
    row = db.execute("SELECT owner_id,title,description,page_contract FROM authored_pages WHERE id=? AND stage='dev'",
                     (page_id,)).fetchone()
    if row is None or not _may_read_post(db, page_id, row["owner_id"], actor, caps):
        raise PageError("development post not found", 404)
    title = html.escape(row["title"])
    description = html.escape(row["description"])
    contract = json.loads(row["page_contract"]) if row["page_contract"] else None
    detail = ("<h2>Page contract</h2><pre>" + html.escape(json.dumps(contract, indent=2)) + "</pre>"
              if contract else "<p>This post has no declared page contract.</p>")
    detail += dev_page_projects.section(db, page_id, courtyard="dev_ui" in caps)
    selected = publication_reconciliation.versions(db, page_id)["default"] if origin else None
    product = ""
    if selected:
        url = origin + "/p/" + selected + "/"
        declared = descriptor(db, selected, site="release")["page_contract"] is not None
        product = _product_frame(title, url, origin, declared=declared, fit="content") + f'<p><a href="{url}" rel="noreferrer">Open full page</a></p>'
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{title}</title>'
            '<style>body{margin:0;font:1rem system-ui;color-scheme:light dark}main{padding:1rem}'
            'h1{font-size:1.25rem}iframe{width:100%;height:72vh;border:0}pre{overflow:auto}'
            'summary{cursor:pointer}details{margin:1rem 0}</style><main>'
            f'<h1>{title}</h1>{product}<p>{description}</p><details><summary>Development</summary>{detail}</details></main></html>').encode()


def read_bundle_url(db, url, *, site, actor=None):
    page_id, path = bundle_asset_ref(db, url, site=site, actor=actor)
    return read(db, page_id, site=site, actor=actor, path=path)


def bundle_asset_ref(db, url, *, site, actor=None):
    """Resolve the absolute URLs emitted by the existing Turing site bundle."""
    match = BUNDLE_URL.fullmatch(url)
    if match is None:
        raise PageError("page asset not found", 404)
    route = url[:match.start(3)]
    row = db.execute("SELECT id FROM authored_pages WHERE bundle_route=? AND "
                     "(stage='release' OR (?='dev' AND owner_id=?)) "
                     "ORDER BY CASE stage WHEN 'release' THEN 0 ELSE 1 END LIMIT 1",
                     (route, site, actor)).fetchone()
    replica_id = publication_reconciliation.bundle_alias(db, route, match[3], row["id"] if row else None)
    if row is None and not replica_id:
        raise PageError("page asset not found", 404)
    return (row["id"] if row else replica_id), match[3]


def comment_kind():
    """A signed-in reader can discuss a release or a development post in their current audience."""
    import sqlite3
    from meowdoku import comments

    def row(db, ref):
        try:
            found = db.execute("SELECT p.owner_id, p.stage, p.title, u.username FROM authored_pages p "
                               "JOIN users u ON u.id = p.owner_id WHERE p.id = ?", (ref,)).fetchone()
        except sqlite3.OperationalError:
            found = None                          # no pages table yet: no such page
        if found is None:
            raise comments.CommentError("no such page", 404)
        return found

    def may(db, who, ref):
        owner_id, stage, _title, _author = row(db, ref)
        return True if stage == "release" or _may_read_post(db, ref, owner_id, who["user_id"], who.get("caps", ())) else "private development post"
    def tell(db, ref, made):
        _owner_id, stage, _title, author = row(db, ref)
        # Earlier writers of a private post can lose access before another reply.
        return {author} | comments.writers(db, "page", ref) if stage == "release" else {author}

    return comments.Kind(may_read=may, may_write=may, tell=tell,
                         label=lambda db, ref: f"the page {row(db, ref)[2]}")

