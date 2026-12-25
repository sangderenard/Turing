"""The central checkout: the service makes an account's branch and working folder and does its Git; the lander lands it."""
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from meowdoku import branch_gate, branch_review, central_checkout  # noqa: E402

ADMIN, ANN, BOB = 1, 2, 3


def run(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def world(tmp_path):
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True)
    for key, value in (("user.name", "t"), ("user.email", "t@example.invalid"), ("commit.gpgsign", "false")):
        run(work, "config", key, value)
    run(work, "remote", "add", "origin", str(remote))
    (work / "base.txt").write_text("base\n", encoding="utf-8")
    run(work, "add", "base.txt")
    run(work, "commit", "-q", "-m", "base")
    run(work, "push", "-q", "origin", "main")
    db = sqlite3.connect(tmp_path / "accounts.db", isolation_level=None)
    db.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL)")
    db.execute("CREATE TABLE account_roles (user_id INTEGER PRIMARY KEY, role TEXT NOT NULL)")
    db.executemany("INSERT INTO users VALUES (?,?)", [(ADMIN, "admin"), (ANN, "ann"), (BOB, "bob")])
    db.execute("INSERT INTO account_roles VALUES (?, 'admin')", (ADMIN,))
    policy = {**branch_gate.DEFAULTS, "lock": "enforce", "repositories": {"work": {"path": str(work), "default": "main"}}}
    return {"remote": remote, "work": work, "db": db, "policy": policy, "root": tmp_path / "state" / "checkouts"}


def call(world, operation, user=ANN, username="ann", **body):
    return central_checkout.run(world["db"], world["policy"], world["root"], user_id=user, username=username,
                                operation=operation, body={"repository": "work", **body})


def test_read_pages_preserve_whole_lines_and_byte_limited_continuation(world, monkeypatch):
    call(world, "open", branch="ann/paged")
    target = {"branch": "ann/paged", "path": "base.txt"}
    source = "first\r\nβeta\r\nlast"
    call(world, "write", **target, text=source)
    monkeypatch.setattr(central_checkout, "MAX_READ_PAGE_BYTES", 8)

    assert call(world, "read", **target)["text"] == source
    first = call(world, "read", **target, start_line=1, line_count=3)
    assert (first["text"], first["bytes"], first["lines"], first["next_line"]) == ("first\r\n", 7, 1, 2)
    second = call(world, "read", **target, start_line=first["next_line"], line_count=1)
    assert (second["text"], second["bytes"], second["next_line"]) == ("βeta\r\n", 7, 3)
    last = call(world, "read", **target, start_line=second["next_line"])
    assert (last["text"], last["next_line"]) == ("last", None)
    eof = call(world, "read", **target, start_line=10**30)
    assert (eof["text"], eof["lines"], eof["next_line"]) == ("", 0, None)

    for invalid in ({"start_line": True}, {"start_line": None}, {"line_count": 1001}):
        with pytest.raises(central_checkout.CheckoutError) as denied:
            call(world, "read", **target, **invalid)
        assert denied.value.status == 400

    with pytest.raises(central_checkout.CheckoutError) as denied:
        call(world, "read", user=BOB, username="bob", **target, line_count=1)
    assert denied.value.status == 404

    monkeypatch.setattr(central_checkout, "MAX_READ_PAGE_BYTES", 6)
    with pytest.raises(central_checkout.CheckoutError, match="requested line") as oversized:
        call(world, "read", **target, line_count=1)
    assert oversized.value.status == 413


def test_pinned_pages_read_the_commit_across_draft_changes_and_reject_stale_head(world):
    branch = "ann/pinned-pages"
    call(world, "open", branch=branch)
    branch_review.set_identity(world["db"], user_id=ANN, name="Ann", email="ann@example.invalid")
    target = {"branch": branch, "path": "base.txt"}
    call(world, "write", **target, text=" first  \nβeta  ")
    head = call(world, "commit", branch=branch, message="Set committed page fixture")["head"]
    pinned = {**target, "expected_head": head}

    first = call(world, "read", **pinned, line_count=1)
    assert (first["text"], first["head"], first["next_line"]) == (" first  \n", head, 2)
    draft = "draft first\ndraft second\n"
    call(world, "write", **target, text=draft)

    second = call(world, "read", **pinned, start_line=first["next_line"])
    assert (second["text"], second["head"], second["next_line"]) == ("βeta  ", head, None)
    assert call(world, "read", **pinned)["text"] == draft

    call(world, "commit", branch=branch, message="Advance beyond pinned page fixture")
    with pytest.raises(central_checkout.CheckoutError, match="moved") as stale:
        call(world, "read", **pinned, start_line=first["next_line"])
    assert stale.value.status == 409


def test_two_pinned_editors_resolve_one_private_draft_and_reject_a_moved_head(world):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    opened = call(world, "open", branch="ann/pinned")
    target = {"branch": "ann/pinned", "path": "base.txt", "expected_head": opened["head"]}
    a = call(world, "read", **target)
    b = call(world, "read", **target)
    assert a == b and a["text"].strip() == "base"
    gate = Barrier(2)
    database = world["db"].execute("PRAGMA database_list").fetchone()[2]
    def save(text):
        conn = sqlite3.connect(database, isolation_level=None)
        try:
            gate.wait(timeout=5)
            try:
                result = call({**world, "db": conn}, "edit", **target, expected_sha256=a["sha256"], new=text)
                return 200, result["sha256"]
            except central_checkout.CheckoutError as error:
                return error.status, error.message
        finally:
            conn.close()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, ["one draft\n", "other draft\n"]))
    assert sorted(code for code, _ in results) == [200, 409]
    saved = call(world, "read", **target)
    assert saved["text"] in ("one draft\n", "other draft\n")
    assert saved["sha256"] == next(value for code, value in results if code == 200)
    assert (world["work"] / "base.txt").read_text().strip() == "base"
    with pytest.raises(central_checkout.CheckoutError) as denied:
        call(world, "read", user=BOB, username="bob", **target)
    assert denied.value.status == 404
    branch_review.set_identity(world["db"], user_id=ANN, name="Ann", email="ann@example.invalid")
    committed = call(world, "commit", branch=target["branch"], message="Review this private draft")
    assert committed["head"] != opened["head"]
    with pytest.raises(central_checkout.CheckoutError, match="moved") as stale:
        call(world, "edit", **target, expected_sha256=saved["sha256"], new="stale")
    assert stale.value.status == 409
    assert (world["work"] / "base.txt").read_text().strip() == "base"


def test_an_account_edits_commits_and_lands_without_running_git(world):
    db = world["db"]
    opened = call(world, "open", branch="ann/first")
    assert opened["head"] == run(world["work"], "rev-parse", "origin/main"), "made from the remote's default branch"
    assert branch_review.owner(db, "work", "ann/first")["user_id"] == ANN, "the SQL checkout is part of opening"
    folder = Path(db.execute("SELECT path FROM checkouts").fetchone()[0])
    assert folder.parent.parent.parent == world["root"] and folder.is_dir(), "the working folder is in the state root"

    call(world, "write", branch="ann/first", path="notes/hello.txt", text="hello\r\nworld\n")
    assert (folder / "notes" / "hello.txt").read_bytes() == b"hello\r\nworld\n", "bytes as given, no newline translation"
    assert call(world, "read", branch="ann/first", path="notes/hello.txt")["text"] == "hello\r\nworld\n"
    call(world, "write", branch="ann/first", path="base.txt", text="base, changed\n")
    listed = call(world, "files", branch="ann/first")["entries"]
    assert [e["name"] for e in listed] == ["notes", "base.txt"] and ".git" not in [e["name"] for e in listed]
    assert {c["path"] for c in call(world, "status", branch="ann/first")["changes"]} == {"base.txt", "notes/hello.txt"}
    assert "+base, changed" in call(world, "diff", branch="ann/first")["diff"]

    with pytest.raises(central_checkout.CheckoutError, match="declare your Git author identity"):
        call(world, "commit", branch="ann/first", message="first")
    branch_review.set_identity(db, user_id=ANN, name="Ann", email="ann@example.invalid")
    head = call(world, "commit", branch="ann/first", message="Ann's first change")["head"]
    assert run(world["work"], "rev-parse", "refs/heads/ann/first") == head, "the branch is in the core repository"
    assert run(world["work"], "log", "-1", "--format=%an <%ae>", head) == "Ann <ann@example.invalid>"
    assert not call(world, "status", branch="ann/first")["changes"]

    branch_review.submit(db, user_id=ANN, username="ann", repository="work", branch="ann/first", base="main", head=head,
                         timeout_s=0, delete_branch=False, known=["work"], now=1000.0)
    done = branch_gate.land(world["policy"], db, apply=True, now=2000.0, log=lambda line: None)
    assert [entry["action"] for entry in done] == ["landed"], "the lander finds and lands it unchanged"
    assert run(world["remote"], "rev-parse", "main") == head

    closed = call(world, "close", branch="ann/first")
    assert closed["closed"] and not folder.exists()
    assert run(world["work"], "rev-parse", "refs/heads/ann/first") == head, "closing keeps the branch"
    calls = [r[0] for r in db.execute("SELECT operation FROM checkout_calls WHERE ok = 1 ORDER BY id")]
    assert calls[0] == "open" and calls[-1] == "close" and "commit" in calls, "every call is recorded"


@pytest.mark.parametrize("path", ["../escape.txt", "..\\escape.txt", ".git/config", "a/.GIT/x", "C:/x.txt", "con.txt",
                                  "aux", "a:stream", "dot.", "space ", "q?.txt", "a/../../b"])
def test_a_path_stays_inside_the_working_folder(world, path):
    call(world, "open", branch="ann/paths")
    with pytest.raises(central_checkout.CheckoutError):
        call(world, "write", branch="ann/paths", path=path, text="x")
    assert db_failures(world) >= 1, "a refusal is recorded too"


def db_failures(world):
    return world["db"].execute("SELECT COUNT(*) FROM checkout_calls WHERE ok = 0").fetchone()[0]


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows thing")
def test_a_junction_inside_the_working_folder_is_not_followed(world, tmp_path):
    call(world, "open", branch="ann/junction")
    folder = Path(world["db"].execute("SELECT path FROM checkouts").fetchone()[0])
    outside = tmp_path / "outside"
    outside.mkdir()
    subprocess.run(["cmd", "/c", "mklink", "/J", str(folder / "door"), str(outside)], check=True, capture_output=True)
    for operation, extra in (("write", {"text": "x"}), ("read", {}), ("files", {})):
        with pytest.raises(central_checkout.CheckoutError, match="link"):
            call(world, operation, branch="ann/junction", path="door/secret.txt" if operation != "files" else "door", **extra)
    assert not any(outside.iterdir())
    assert "door" not in [e["name"] for e in call(world, "files", branch="ann/junction")["entries"]]


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows thing")
def test_a_workspace_reached_through_a_junction_keeps_its_checkouts(world, tmp_path):
    """The whole workspace may move to another drive behind a link: Git then registers folders by their real path."""
    call(world, "open", branch="ann/before")
    real, link = world["root"].parent, tmp_path / "linked"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(real)], check=True, capture_output=True)
    through = {**world, "root": link / "checkouts"}
    for branch in ("ann/before", "ann/after"):          # recorded by its real path, then through the link
        call(through, "open", branch=branch)
        call(through, "write", branch=branch, path="note.txt", text=branch)
        assert [change["path"] for change in call(through, "status", branch=branch)["changes"]] == ["note.txt"]
        call(through, "remove", branch=branch, path="note.txt")
        assert call(through, "close", branch=branch)["closed"]
    assert world["db"].execute("SELECT COUNT(*) FROM checkouts").fetchone()[0] == 0


def test_partial_removal_preserves_residual_files_until_close_can_finish(world):
    branch = "ann/partial"
    call(world, "open", branch=branch)
    folder = Path(world["db"].execute("SELECT path FROM checkouts").fetchone()[0])
    run(world["work"], "worktree", "remove", str(folder))
    folder.mkdir()
    receipt = folder / "notes.txt"
    receipt.write_text("keep until inspected")
    for operation in ("open", "status", "close"):
        with pytest.raises(central_checkout.CheckoutError, match="incomplete working folder"):
            call(world, operation, branch=branch)
    assert receipt.read_text() == "keep until inspected"
    receipt.unlink()
    folder.rmdir()
    assert call(world, "close", branch=branch)["closed"]
    assert world["db"].execute("SELECT COUNT(*) FROM checkouts").fetchone()[0] == 0


def test_close_git_failure_after_deregistration_preserves_row_loan_and_residue(world, monkeypatch):
    from meowdoku import branch_servers
    monkeypatch.setattr(branch_servers, "SERVED", ("work",))
    branch = "ann/interrupted"
    opened = call(world, "open", branch=branch)
    assert opened["server"].get("instance"), opened["server"]
    db = world["db"]
    folder = Path(db.execute("SELECT path FROM checkouts WHERE repository = 'work' AND branch = ?", (branch,)).fetchone()[0])
    original_git = branch_gate.git
    residue = folder / "unreadable-cache.txt"

    def interrupted_git(path, *args, **kwargs):
        if args[:2] == ("worktree", "remove"):
            original_git(path, *args, **kwargs)
            folder.mkdir()
            residue.write_text("preserve this file", encoding="utf-8")
            raise branch_gate.GateError("Git stopped after deregistering the worktree")
        return original_git(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(branch_gate, "git", interrupted_git)
        with pytest.raises(central_checkout.CheckoutError, match="Git stopped") as refused:
            call(world, "close", branch=branch)
    assert refused.value.status == 409
    assert residue.read_text(encoding="utf-8") == "preserve this file"
    assert db.execute("SELECT path FROM checkouts WHERE repository = 'work' AND branch = ?", (branch,)).fetchone()[0] == str(folder)
    assert db.execute("SELECT COUNT(*) FROM branch_servers WHERE repository = 'work' AND branch = ?", (branch,)).fetchone()[0] == 1
    with pytest.raises(central_checkout.CheckoutError, match="incomplete working folder") as status:
        call(world, "status", branch=branch)
    assert status.value.status == 409
    assert residue.exists() and db.execute("SELECT COUNT(*) FROM checkouts WHERE branch = ?", (branch,)).fetchone()[0] == 1
    residue.unlink()
    folder.rmdir()
    assert call(world, "close", branch=branch)["closed"]
    assert db.execute("SELECT COUNT(*) FROM checkouts WHERE branch = ?", (branch,)).fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM branch_servers WHERE branch = ?", (branch,)).fetchone()[0] == 0


def test_unreadable_cache_stops_close_before_git_can_deregister(world, monkeypatch):
    branch = "ann/cache"
    call(world, "open", branch=branch)
    folder = Path(world["db"].execute("SELECT path FROM checkouts").fetchone()[0])
    cache = folder / ".pytest_cache"
    cache.mkdir()
    scan = os.scandir

    def checked_scan(path):
        if Path(path) == cache:
            raise PermissionError(13, "Permission denied", str(cache))
        return scan(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", checked_scan)
        with pytest.raises(central_checkout.CheckoutError, match="cannot inspect"):
            call(world, "close", branch=branch)
    assert (folder / ".git").is_file() and not call(world, "status", branch=branch)["changes"]
    assert call(world, "close", branch=branch)["closed"]


def test_one_account_never_reaches_anothers_checkout_or_branch(world):
    call(world, "open", branch="ann/mine")
    call(world, "write", branch="ann/mine", path="a.txt", text="ann's")
    for operation in ("read", "write", "status", "commit", "close"):
        with pytest.raises(central_checkout.CheckoutError) as refused:
            call(world, operation, user=BOB, username="bob", branch="ann/mine", path="a.txt", text="bob's", message="m")
        assert refused.value.status == 404
    with pytest.raises(central_checkout.CheckoutError) as taken:
        call(world, "open", user=BOB, username="bob", branch="ann/mine")
    assert taken.value.status == 409


def test_an_existing_or_default_branch_is_not_taken_over(world):
    run(world["work"], "branch", "someone/else", "main")
    with pytest.raises(central_checkout.CheckoutError, match="already exists"):
        call(world, "open", branch="someone/else")
    assert branch_review.owner(world["db"], "work", "someone/else") is None, "a refused open registers nothing"
    with pytest.raises(central_checkout.CheckoutError, match="default branch"):
        call(world, "open", branch="main")
    with pytest.raises(central_checkout.CheckoutError):
        call(world, "open", branch="../main")
    with pytest.raises(central_checkout.CheckoutError) as unknown:
        call(world, "open", branch="ann/x", repository="elsewhere")
    assert unknown.value.status == 404


def test_reopening_returns_the_same_checkout_and_closing_needs_a_commit(world):
    first = call(world, "open", branch="ann/again")
    assert call(world, "open", branch="ann/again")["head"] == first["head"]
    assert world["db"].execute("SELECT COUNT(*) FROM checkouts").fetchone()[0] == 1
    call(world, "write", branch="ann/again", path="x.txt", text="x")
    with pytest.raises(central_checkout.CheckoutError, match="uncommitted"):
        call(world, "close", branch="ann/again")
    call(world, "remove", branch="ann/again", path="x.txt")
    assert call(world, "close", branch="ann/again")["closed"]
    reopened = call(world, "open", branch="ann/again")
    assert reopened["head"] == first["head"], "the branch was kept; opening it again makes a new working folder"


def test_large_binary_and_unknown_operations_are_refused(world):
    call(world, "open", branch="ann/limits")
    folder = Path(world["db"].execute("SELECT path FROM checkouts").fetchone()[0])
    (folder / "blob.bin").write_bytes(b"\0\1\2")
    with pytest.raises(central_checkout.CheckoutError, match="binary"):
        call(world, "read", branch="ann/limits", path="blob.bin")
    with pytest.raises(central_checkout.CheckoutError) as large:
        call(world, "write", branch="ann/limits", path="big.txt", text="x" * (central_checkout.MAX_FILE_BYTES + 1))
    assert large.value.status == 413
    with pytest.raises(central_checkout.CheckoutError) as unknown:
        call(world, "push", branch="ann/limits")
    assert unknown.value.status == 404


class Handler:
    """A request as server.py's handler presents it to http_route: _body_json refuses a body over its limit (400)."""

    def __init__(self, path, body, user, username, caps=("dev_ui",)):
        raw = json.dumps(body).encode("utf-8")
        self.path, self.headers, self._raw, self.sent = path, {"Content-Type": "application/json",
                                                             "Content-Length": str(len(raw))}, raw, None
        self._user, self._username, self._capset = user, username, set(caps)

    def _principal(self):
        from types import SimpleNamespace
        return SimpleNamespace(user_id=self._user, username=self._username)

    def _caps(self):
        return self._capset

    def _body_json(self, limit):
        if not 0 < len(self._raw) <= limit:
            self._json({"error": "body size is invalid"}, 400)
            return None
        return json.loads(self._raw)

    def _json(self, payload, status=200):
        self.sent = (status, payload)


def poster(world):
    db_file = world["db"].execute("PRAGMA database_list").fetchone()[2]

    def post(operation, body, user=ANN, username="ann", caps=("dev_ui",)):
        handler = Handler(f"/api/checkouts/{operation}", body, user, username, caps)
        central_checkout.http_route(handler, handler.path, "POST", policy=world["policy"], accounts_db=db_file,
                                    root=world["root"])
        return handler.sent
    return post


def test_rest_takes_the_account_from_the_session_only(world):
    post = poster(world)
    status, answer = post("open", {"repository": "work", "branch": "ann/rest", "user_id": BOB})
    assert status == 200 and branch_review.owner(world["db"], "work", "ann/rest")["user_id"] == ANN, "a body's user is ignored"
    assert post("open", {"repository": "work", "branch": "ann/rest2"}, user=None, username=None)[0] == 401
    assert post("open", {"repository": "work", "branch": "ann/rest2"}, caps=())[0] == 403
    assert post("read", {"repository": "work", "branch": "ann/rest", "path": "../x"})[0] == 400


def test_a_full_file_in_its_worst_json_escape_passes_the_route_body_limit(world, monkeypatch):
    """Issue 6d7b113d: JSON writes a control character as six bytes, and a 2-byte accented one as six."""
    monkeypatch.setattr(central_checkout, "MAX_FILE_BYTES", 1000)
    post = poster(world)
    assert post("open", {"repository": "work", "branch": "ann/escape"})[0] == 200
    for name, text in (("control.txt", "\x01" * 1000), ("accented.txt", "é" * 500)):
        assert len(text.encode("utf-8")) == 1000
        body = {"repository": "work", "branch": "ann/escape", "path": name, "text": text}
        assert len(json.dumps(body).encode("utf-8")) > 3 * 1000, "the old limit refused it"
        status, answer = post("write", body)
        assert status == 200 and answer["bytes"] == 1000, answer
    body = {"repository": "work", "branch": "ann/escape", "path": "accented.txt", "old": "é" * 400,
            "new": "è" * 400}
    assert len(json.dumps(body).encode("utf-8")) > 3 * 1000, "the old limit refused it"
    status, answer = post("edit", body)
    assert status == 200, answer
    assert (folder_of(world) / "accented.txt").read_text(encoding="utf-8") == "è" * 400 + "é" * 100


def test_a_full_replacement_edit_carries_two_worst_escaped_texts_through_the_route(world, monkeypatch):
    """Review d16933d0 (codex 861, operator-gpt 862): edit's old and new are each a full file.

    The envelope is made small too, so it cannot hide a one-text bound behind its own size.
    """
    monkeypatch.setattr(central_checkout, "MAX_FILE_BYTES", 1000)
    monkeypatch.setattr(central_checkout, "ENVELOPE_BYTES", 1000)
    post = poster(world)
    assert post("open", {"repository": "work", "branch": "ann/replace"})[0] == 200
    old, new = "\x01" * 1000, "\x02" * 1000
    assert post("write", {"repository": "work", "branch": "ann/replace", "path": "c.txt", "text": old})[0] == 200
    body = {"repository": "work", "branch": "ann/replace", "path": "c.txt", "old": old, "new": new}
    assert len(json.dumps(body).encode("utf-8")) > central_checkout.body_limit("write"), "a one-text bound refuses it"
    status, answer = post("edit", body)
    assert status == 200, answer
    assert (folder_of(world) / "c.txt").read_bytes() == new.encode("utf-8")


def test_the_file_size_rule_still_refuses_one_byte_over_through_the_route(world, monkeypatch):
    monkeypatch.setattr(central_checkout, "MAX_FILE_BYTES", 1000)
    monkeypatch.setattr(central_checkout, "ENVELOPE_BYTES", 1000)
    post = poster(world)
    assert post("open", {"repository": "work", "branch": "ann/over"})[0] == 200
    status, answer = post("write", {"repository": "work", "branch": "ann/over", "path": "big.txt", "text": "a" * 1001})
    assert status == 413, answer
    assert not (folder_of(world) / "big.txt").exists()
    kept = "\x01" * 1000
    assert post("write", {"repository": "work", "branch": "ann/over", "path": "c.txt", "text": kept})[0] == 200
    status, answer = post("edit", {"repository": "work", "branch": "ann/over", "path": "c.txt", "old": kept,
                                   "new": kept + "a"})
    assert status == 413, answer
    assert (folder_of(world) / "c.txt").read_bytes() == kept.encode("utf-8"), "a refused edit changes nothing"


def test_the_body_limit_holds_the_worst_escape_of_each_operation():
    full = "\x01" * central_checkout.MAX_FILE_BYTES
    write = json.dumps({"path": "a.txt", "text": full}).encode("utf-8")
    assert len(write) <= central_checkout.body_limit("write")
    edit = json.dumps({"path": "a.txt", "old": full, "new": full}).encode("utf-8")
    assert len(edit) > central_checkout.body_limit("write")
    assert len(edit) <= central_checkout.body_limit("edit")


def folder_of(world):
    return Path(world["db"].execute("SELECT path FROM checkouts").fetchone()[0])


def test_exact_edit_replaces_known_text_and_refuses_ambiguity(world):
    call(world, "open", branch="ann/exact")
    folder = folder_of(world)
    call(world, "write", branch="ann/exact", path="a.txt", text="one\ntwo\ntwo\n")
    done = call(world, "edit", branch="ann/exact", path="a.txt", old="one", new="ONE")
    assert done["format"] == "exact" and (folder / "a.txt").read_text(encoding="utf-8") == "ONE\ntwo\ntwo\n"
    with pytest.raises(central_checkout.CheckoutError, match="occurs 2 time"):
        call(world, "edit", branch="ann/exact", path="a.txt", old="two", new="2")
    call(world, "edit", branch="ann/exact", path="a.txt", old="two", new="2", count=2)
    assert (folder / "a.txt").read_text(encoding="utf-8") == "ONE\n2\n2\n"
    with pytest.raises(central_checkout.CheckoutError, match="occurs 0 time"):
        call(world, "edit", branch="ann/exact", path="a.txt", old="three", new="3")
    call(world, "write", branch="ann/exact", path="w.txt", text="x\r\ny\r\n")
    call(world, "edit", branch="ann/exact", path="w.txt", old="x\ny", new="x\nz")
    assert (folder / "w.txt").read_bytes() == b"x\r\nz\r\n", "Windows line endings in the file are kept"
    with pytest.raises(central_checkout.CheckoutError):
        call(world, "edit", branch="ann/exact", path="../a.txt", old="ONE", new="1")


UNIFIED = """--- a/base.txt
+++ b/base.txt
@@ -1 +1 @@
-base
+base, patched
diff --git a/new.txt b/new.txt
new file mode 100644
--- /dev/null
+++ b/new.txt
@@ -0,0 +1 @@
+hello
"""


def test_a_unified_diff_is_checked_then_applied(world):
    call(world, "open", branch="ann/unified")
    folder = folder_of(world)
    done = call(world, "edit", branch="ann/unified", patch=UNIFIED)
    assert done["format"] == "unified" and done["files"] == ["base.txt", "new.txt"]
    assert (folder / "base.txt").read_text(encoding="utf-8") == "base, patched\n"
    assert (folder / "new.txt").read_text(encoding="utf-8") == "hello\n"
    stale = UNIFIED.split("diff --git")[0]                # base.txt no longer reads "base": the hunk cannot apply
    with pytest.raises(central_checkout.CheckoutError, match="nothing was changed"):
        call(world, "edit", branch="ann/unified", patch=stale)
    assert (folder / "base.txt").read_text(encoding="utf-8") == "base, patched\n"
    for refused in ("--- a/../x.txt\n+++ b/../x.txt\n@@ -0,0 +1 @@\n+x\n",
                    "--- a/.git/config\n+++ b/.git/config\n@@ -0,0 +1 @@\n+x\n",
                    "diff --git a/b.bin b/b.bin\nGIT binary patch\nliteral 3\n",
                    "diff --git a/l b/l\nnew file mode 120000\n--- /dev/null\n+++ b/l\n@@ -0,0 +1 @@\n+..\n",
                    "just some text\n"):
        with pytest.raises(central_checkout.CheckoutError):
            call(world, "edit", branch="ann/unified", patch=refused)
    assert not (folder.parent / "x.txt").exists()


CODEX = """*** Begin Patch
*** Add File: docs/notes.md
+# Notes
+first
*** Update File: base.txt
@@
-base
+base, by codex
*** End Patch
"""


def test_a_codex_patch_applies_whole_or_not_at_all(world):
    call(world, "open", branch="ann/codex")
    folder = folder_of(world)
    done = call(world, "edit", branch="ann/codex", patch=CODEX)
    assert done["format"] == "codex" and done["files"] == ["base.txt", "docs/notes.md"]
    assert (folder / "docs" / "notes.md").read_text(encoding="utf-8") == "# Notes\nfirst\n"
    assert (folder / "base.txt").read_text(encoding="utf-8") == "base, by codex\n"
    moved = """*** Begin Patch
*** Update File: docs/notes.md
*** Move to: docs/renamed.md
@@ # Notes
-first
+second
*** End Patch"""
    call(world, "edit", branch="ann/codex", patch=moved)
    assert not (folder / "docs" / "notes.md").exists()
    assert (folder / "docs" / "renamed.md").read_text(encoding="utf-8") == "# Notes\nsecond\n"
    broken = """*** Begin Patch
*** Add File: should-not-exist.txt
+x
*** Update File: base.txt
@@
-this line is not there
+y
*** End Patch"""
    with pytest.raises(central_checkout.CheckoutError, match="not in the file"):
        call(world, "edit", branch="ann/codex", patch=broken)
    assert not (folder / "should-not-exist.txt").exists(), "a patch that fails part-way writes nothing"
    call(world, "edit", branch="ann/codex", patch="*** Begin Patch\n*** Delete File: docs/renamed.md\n*** End Patch\n")
    assert not (folder / "docs" / "renamed.md").exists()
    with pytest.raises(central_checkout.CheckoutError):
        call(world, "edit", branch="ann/codex", patch="*** Begin Patch\n*** Add File: ../out.txt\n+x\n*** End Patch\n")
    recorded = [r[0] for r in world["db"].execute("SELECT path FROM checkout_calls WHERE operation = 'edit' AND ok = 1")]
    assert "base.txt,docs/notes.md" in recorded, "a patch's call records the files it changed"


def test_merge_brings_a_registered_branch_in_and_a_conflict_is_resolved_through_edit(world):
    """[MERGE] A meta review is made through the checkout: merge, resolve with edit, commit; never a command line."""
    db = world["db"]
    branch_review.set_identity(db, user_id=ANN, name="Ann", email="ann@example.invalid")
    branch_review.set_identity(db, user_id=BOB, name="Bob", email="bob@example.invalid")
    call(world, "open", branch="ann/a")
    call(world, "write", branch="ann/a", path="base.txt", text="base, Ann\n")
    call(world, "write", branch="ann/a", path="ann.txt", text="ann\n")
    ann_tip = call(world, "commit", branch="ann/a", message="Ann")["head"]
    call(world, "open", BOB, "bob", branch="bob/b")
    call(world, "write", BOB, "bob", branch="bob/b", path="base.txt", text="base, Bob\n")
    bob_tip = call(world, "commit", BOB, "bob", branch="bob/b", message="Bob")["head"]
    call(world, "open", branch="ann/meta")

    with pytest.raises(central_checkout.CheckoutError, match="another branch"):
        call(world, "merge", branch="ann/meta", **{"from": "ann/meta"})
    with pytest.raises(central_checkout.CheckoutError, match="registered branch"):
        run(world["work"], "branch", "stray", "main")
        call(world, "merge", branch="ann/meta", **{"from": "stray"})
    with pytest.raises(central_checkout.CheckoutError, match="not a branch name"):
        call(world, "merge", branch="ann/meta", **{"from": "bad..name"})

    clean = call(world, "merge", branch="ann/meta", **{"from": "ann/a"})
    assert clean["commit"] == ann_tip and run(world["work"], "rev-parse", f"{clean['head']}^2") == ann_tip, "two parents"
    assert call(world, "merge", branch="ann/meta", **{"from": "ann/a"})["already"], "nothing to bring in twice"

    torn = call(world, "merge", branch="ann/meta", **{"from": "bob/b"})
    assert torn["conflicts"] == ["base.txt"] and torn["head"] == clean["head"], "a conflict leaves the merge unfinished"
    assert call(world, "status", branch="ann/meta")["merging"] == [bob_tip]
    with pytest.raises(central_checkout.CheckoutError, match="unfinished"):
        call(world, "close", branch="ann/meta")
    with pytest.raises(central_checkout.CheckoutError, match="conflict markers: base.txt"):
        call(world, "commit", branch="ann/meta", message="meta")

    call(world, "merge", branch="ann/meta", abort=True)
    assert call(world, "status", branch="ann/meta")["merging"] == [] and not call(world, "status", branch="ann/meta")["changes"]
    call(world, "merge", branch="ann/meta", **{"from": "bob/b"})
    call(world, "write", branch="ann/meta", path="base.txt", text="base, Ann and Bob\n")
    done = call(world, "commit", branch="ann/meta", message="Meta: Ann and Bob agree")
    assert done["merged"] == [bob_tip]
    for tip in (ann_tip, bob_tip):
        assert subprocess.run(["git", "-C", str(world["work"]), "merge-base", "--is-ancestor", tip, done["head"]]).returncode == 0
    assert run(world["work"], "show", f"{done['head']}:base.txt") == "base, Ann and Bob"
    assert call(world, "merge", branch="ann/meta", **{"from": "main"})["already"], "the default branch is a source too"
