"""Creator-selected contracts on signed-in development posts."""
import html
import json

from meowdoku import authored_pages, branch_gate, central_checkout, project_open, project_space


def ensure(db):
    db.execute("""CREATE TABLE IF NOT EXISTS dev_page_projects (
        page_id TEXT PRIMARY KEY REFERENCES authored_pages(id), project TEXT, input_name TEXT,
        contracts TEXT, revision INTEGER NOT NULL)""")


def _state(db, page_id):
    row = db.execute("SELECT project,input_name,revision FROM dev_page_projects WHERE page_id=?", (page_id,)).fetchone()
    return dict(row) if row else {"project": None, "input_name": None, "revision": 0}


def editor(db, page_id, actor, caps, *, body=None, deploy=None, content=None, accounts=None):
    from src.compiler.abstract_ui_input_contract import INPUT_CONTRACT_DIRECTORY, load_input_contract

    authored_pages.sharing(db, actor, page_id)  # creator and existing development post
    if "dev_ui" not in caps:
        raise authored_pages.PageError("this needs dev_ui", 403)
    ensure(db)
    opened = {p["identity"]: p for p in project_open.projects_of(db, actor) if p["head"]}
    names = sorted(p.name for p in INPUT_CONTRACT_DIRECTORY.glob("*.yaml") if p.is_file())
    state = _state(db, page_id)
    if body is None:
        return {**state, "projects": sorted(opened), "input_names": names}
    if not isinstance(body, dict) or set(body) != {"project", "input_name", "revision"}:
        raise authored_pages.PageError("expected project, input_name and revision")
    identity, name, revision = body["project"], body["input_name"], body["revision"]
    if type(revision) is not int or revision != state["revision"]:
        raise authored_pages.PageError("the binding changed; reload it", 409)
    contracts = None
    if identity is not None or name is not None:
        if not isinstance(identity, str) or identity not in opened or (name is not None and name not in names):
            raise authored_pages.PageError("select one of your opened projects and an available input contract")
        row = opened[identity]
        username, = db.execute("SELECT username FROM users WHERE id=?", (actor,)).fetchone()
        who = {"user_id": actor, "username": username}
        try:
            policy = branch_gate.load_policy(deploy / "branch_policy.json")
            if row["mode"] == "standalone":
                config = project_space.load_config(deploy / "project_space.json")
                space = project_space.Space(accounts, content, config)
                source = space.run(db, **who, operation="read", body={"identity": identity, "path": "project.yaml"})
            else:
                source = central_checkout.run(db, policy, content / "checkouts", **who, operation="read",
                                              body={key: row[key] for key in ("repository", "branch", "path")})
            contract = project_open._parse(source["text"], policy)
        except (project_open.ProjectError, central_checkout.CheckoutError, project_space.SpaceError) as error:
            raise authored_pages.PageError(str(error), error.status) from None
        except branch_gate.GateError:
            raise authored_pages.PageError("the branch policy is not readable", 503) from None
        if contract.identity != identity or contract.mode != row["mode"] or (
                contract.branch and (contract.branch["repository"], contract.branch["name"]) !=
                (row["repository"], row["branch"])) or (contract.space and contract.space != row["path"]):
            raise authored_pages.PageError("the project's identity or placement differs from its opened record", 409)
        contracts = [contract.page_contract()]
        if name:
            contracts.append(load_input_contract(name).page_contract())
    # One winning update per editor revision, including the first save and a removal.
    changed = db.execute("""INSERT INTO dev_page_projects VALUES (?,?,?,?,1)
        ON CONFLICT(page_id) DO UPDATE SET project=excluded.project,input_name=excluded.input_name,
        contracts=excluded.contracts,revision=dev_page_projects.revision+1 WHERE dev_page_projects.revision=?""",
        (page_id, identity, name, json.dumps(contracts) if contracts else None, revision)).rowcount
    if not changed:
        raise authored_pages.PageError("the binding changed; reload it", 409)
    db.commit()
    return _state(db, page_id)


def section(db, page_id, *, courtyard=False):
    """Called only after development_view has authorized this post's viewer."""
    ensure(db)
    row = db.execute("SELECT contracts FROM dev_page_projects WHERE page_id=?", (page_id,)).fetchone()
    if not row or not row[0]:
        return ""
    parts = []
    if courtyard:
        parts.append('<p><a href="/worldmap.html?page=' + html.escape(page_id, quote=True)
                     + '">Open project courtyard</a></p>')
    parts.append("<h2>Contracts</h2>")
    for contract in json.loads(row[0]):
        parts.append("<details><summary>" + html.escape(contract["identity"]) + "</summary>")
        for file in contract["files"]:
            parts.append("<h3>" + html.escape(file["path"]) + "</h3><pre>" + html.escape(file["text"]) + "</pre>")
        parts.append("<h3>Resolved settings</h3><pre>" + html.escape(json.dumps(contract["resolved"], indent=2))
                     + "</pre></details>")
    return "".join(parts)
