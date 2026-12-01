"""Read-only access to the repository world maps under <state content dir>/worldmap/ (server.py [WORLDMAP], web/worldmap.html).

Layout (written by another tool, never by this module):  worldmap/index.json, worldmap/<owner>__<name>/<commit>/map.json.
The only request-derived parts are a repo dir name and a 40-hex commit; both are validated and the resolved file must stay inside the worldmap dir.
"""
from __future__ import annotations

import gzip
import json
import re
from functools import lru_cache
from urllib.parse import urlencode
from pathlib import Path

REPO_DIR_RE = re.compile(r"^[A-Za-z0-9._-]+__[A-Za-z0-9._-]+$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class WorldMapError(Exception):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.message, self.status = message, status


def root(paths) -> Path:
    return Path(paths.content_dir) / "worldmap"


def index(paths) -> dict:
    """{"repos": [...]}; a missing index is an empty list; a bare-list index file is accepted."""
    file = root(paths) / "index.json"
    if not file.is_file():
        return {"repos": []}
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise WorldMapError("index.json unreadable", 500)
    repos = data.get("repos") if isinstance(data, dict) else data
    return {"repos": [r for r in repos if isinstance(r, dict)] if isinstance(repos, list) else []}


def map_path(paths, repo_dir: str, commit: str) -> Path:
    if not isinstance(repo_dir, str) or not REPO_DIR_RE.match(repo_dir) or repo_dir.startswith(".") or ".." in repo_dir:
        raise WorldMapError("bad repo name", 400)
    if not isinstance(commit, str) or not COMMIT_RE.match(commit):
        raise WorldMapError("bad commit", 400)
    base = root(paths).resolve()
    target = (base / repo_dir / commit / "map.json").resolve()
    if base not in target.parents:
        raise WorldMapError("bad path", 400)
    if not target.is_file():
        raise WorldMapError("no such map", 404)
    return target


def _scan_path(paths, repo, commit):
    directory = map_path(paths, repo, commit).parent
    file = (directory / "world.json.gz").resolve()
    if file.parent != directory or not file.is_file():
        raise WorldMapError("no prepared scan for this commit", 404)
    return file


@lru_cache(maxsize=1)
def _prepared_scan(file, commit, modified, size):
    # Only writer-generated, commit-addressed archives beneath the map root enter this cache.
    try:
        with gzip.open(file, "rt", encoding="utf-8") as stream:
            scan = json.load(stream)
    except (OSError, EOFError, ValueError) as error:
        raise WorldMapError("prepared scan is unreadable", 503) from error
    if scan.get("commit") != commit:
        raise WorldMapError("prepared scan commit differs from its address", 409)
    return scan


def served_unit(paths, repo, commit, address, *, contract=None, page=None):
    from src.compiler.repo_world_unit_world import unit_graph
    from src.compiler.repo_world_units import Treadmill, UnitIndex, project_view

    file = _scan_path(paths, repo, commit)
    stat = file.stat()
    scan = _prepared_scan(file, commit, stat.st_mtime_ns, stat.st_size)
    if contract is None:
        model = UnitIndex(scan)
        roots = [r["identity"] for r in scan["regions"] if r["parent"] is None]
        if len(roots) != 1:
            raise WorldMapError("prepared scan has no unique root courtyard", 409)
        start = roots[0]
        context = {"repo": repo, "commit": commit}
    else:
        model, start = project_view(contract, [scan])
        context = {"page": page}
    if not address:
        first = model.door(start)
        address = first.address(0) if isinstance(first, Treadmill) else first
    def href(target):
        return "/worldmap.html?" + urlencode({**context, "address": target})
    try:
        unit = model.unit(address)
        graph = unit_graph(model, address, href=href)
    except (KeyError, ValueError) as error:
        raise WorldMapError("no such courtyard window", 404) from error
    return {"repo": repo, "commit": commit, "address": address, "region": unit.region, "offset": unit.offset,
            "length": unit.length, "capacity": model.capacity, "graph": graph}


def _project_snapshot(paths, db, page, actor, caps):
    from meowdoku import authored_pages, dev_page_projects
    from src.compiler.project_contract import parse_project_contract

    # Reading the contract or revealing whether a prepared scan exists is a development-post read.
    authored_pages.descriptor(db, page, site="dev", actor=actor, caps=caps)
    dev_page_projects.ensure(db)
    bound = db.execute("""SELECT d.contracts,d.project,a.owner_id FROM dev_page_projects d
        JOIN authored_pages a ON a.id=d.page_id AND a.stage='dev' WHERE d.page_id=?""", (page,)).fetchone()
    if not bound or not bound[0]:
        raise WorldMapError("this post has no bound project commit", 404)
    row = db.execute("SELECT head FROM projects WHERE identity=? AND user_id=?", (bound[1], bound[2])).fetchone()
    if not row or not row[0]:
        raise WorldMapError("this post has no bound project commit", 404)
    head = row[0]
    contract = parse_project_contract(json.loads(bound[0])[0]["files"][0]["text"])
    for item in index(paths)["repos"]:
        repo = item["dir"]
        try:
            _scan_path(paths, repo, head)
        except WorldMapError as error:
            if error.status != 404:
                raise
            continue
        return repo, head, contract, bound[2]
    raise WorldMapError("no prepared scan for the bound project commit", 404)


def _has_checkout(db, actor, contract):
    from meowdoku import central_checkout
    return any((r["repository"], r["branch"]) == (contract.branch["repository"], contract.branch["name"])
               for r in central_checkout.listing(db, actor))


def project_unit(paths, db, page, actor, caps, address):
    repo, head, contract, owner = _project_snapshot(paths, db, page, actor, caps)
    result = served_unit(paths, repo, head, address, contract=contract, page=page)
    if actor == owner and contract.mode == "branch" and _has_checkout(db, actor, contract):
        result["editable_files"] = [lot["module"] for lot in result["graph"]["regions"][0]["buildings"]
                                    if lot["source_kind"] == "file" and contract.includes(lot["module"])]
    return result


def edit_target(paths, db, page, actor, caps, repo, commit, path):
    from src.compiler.repo_world_scan import room_identity

    selected, head, contract, owner = _project_snapshot(paths, db, page, actor, caps)
    if actor != owner or contract.mode != "branch":
        raise WorldMapError("this file has no editable project checkout for this account", 403)
    if (selected, head) != (repo, commit):
        raise WorldMapError("the selected file and bound project revision differ", 409)
    if not isinstance(path, str) or not contract.includes(path):
        raise WorldMapError("file outside the project's selected sources", 404)
    file = _scan_path(paths, repo, head)
    stat = file.stat()
    scan = _prepared_scan(file, head, stat.st_mtime_ns, stat.st_size)
    identity = room_identity(head, path)
    if not any(r["identity"] == identity and r["path"] == path for r in scan["rooms"]):
        raise WorldMapError("file absent from the selected scan", 404)
    if not _has_checkout(db, actor, contract):
        raise WorldMapError("the project's managed checkout is closed", 409)
    return {"repository": contract.branch["repository"], "branch": contract.branch["name"],
            "path": path, "expected_head": head}
