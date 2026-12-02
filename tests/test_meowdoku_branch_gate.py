"""Reviewed changes and branch cleaning, against real temporary Git repositories and a real SQLite database."""
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from meowdoku import branch_gate, branch_review  # noqa: E402

DAY = 86400.0
ADMIN, ANN, BOB = 1, 2, 3
CLEANER = branch_gate.DEFAULTS["cleaner"]


def run(path, *args):
    done = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def commit(work, name, text="x"):
    (work / name).write_text(text, encoding="utf-8")
    run(work, "add", name)
    run(work, "commit", "-q", "-m", f"add {name}")
    return run(work, "rev-parse", "HEAD")


@pytest.fixture
def world(tmp_path):
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True)
    for key, value in (("user.name", "t"), ("user.email", "t@example.invalid"), ("commit.gpgsign", "false")):
        run(work, "config", key, value)
    run(work, "remote", "add", "origin", str(remote))
    commit(work, "base.txt")
    run(work, "push", "-q", "origin", "main")
    db = sqlite3.connect(tmp_path / "accounts.db", isolation_level=None)
    db.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL)")
    db.execute("CREATE TABLE account_roles (user_id INTEGER PRIMARY KEY, role TEXT NOT NULL)")
    db.executemany("INSERT INTO users VALUES (?,?)", [(ADMIN, "admin"), (ANN, "ann"), (BOB, "bob")])
    db.execute("INSERT INTO account_roles VALUES (?, 'admin')", (ADMIN,))
    db.execute("INSERT INTO users VALUES (9, ?)", (CLEANER,))
    db.execute("INSERT INTO account_roles VALUES (9, 'service')")
    policy = {**branch_gate.DEFAULTS, "grace_days": 14, "protected": ["snapshot/*"], "lock": "enforce",
              "repositories": {"work": {"path": str(work), "default": "main"}}}
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(json.dumps({k: v for k, v in policy.items()}), encoding="utf-8")
    return {"remote": remote, "work": work, "db": db, "policy": policy, "policy_file": policy_file, "db_file": tmp_path / "accounts.db"}


def branch(world, name, file=None, push=True):
    """A branch with one commit of its own, pushed; the working tree returns to main."""
    work = world["work"]
    run(work, "checkout", "-q", "-b", name, "main")
    head = commit(work, file or name.replace("/", "_") + ".txt")
    if push:
        run(work, "push", "-q", "origin", name)
    run(work, "checkout", "-q", "main")
    return head


def submit(world, name, head, user=ANN, username="ann", timeout_s=DAY, delete_branch=True, now=1000.0):
    return branch_review.submit(world["db"], user_id=user, username=username, repository="work", branch=name, base="main",
                                head=head, timeout_s=timeout_s, delete_branch=delete_branch, known=["work"], now=now)


def remote_has(world, name):
    return subprocess.run(["git", "-C", str(world["remote"]), "rev-parse", "-q", "--verify", f"refs/heads/{name}"],
                          capture_output=True, text=True).stdout.strip() or None


def actions(done):
    return {entry["branch"]: entry["action"] for entry in done}


def test_silence_is_consent_and_an_objection_stops_the_clock(world):
    db = world["db"]
    made = submit(world, "feature", "a" * 40)
    assert made["standing"] == "waiting" and made["accept_after"] == 1000.0 + DAY
    assert branch_review.get(db, made["id"], 1000.0 + DAY)["standing"] == "accepted"
    with pytest.raises(branch_review.ReviewError) as own:
        branch_review.remark(db, made["id"], user_id=ANN, username="ann", verdict="agree")
    assert own.value.status == 403
    branch_review.remark(db, made["id"], user_id=BOB, username="bob", verdict="object", note="the name is wrong")
    assert branch_review.get(db, made["id"], 1000.0 + 9 * DAY)["standing"] == "objected"
    assert branch_review.landable(db, 1000.0 + 9 * DAY) == []
    branch_review.remark(db, made["id"], user_id=BOB, username="bob", verdict="agree")
    assert branch_review.get(db, made["id"], 1000.0 + 9 * DAY)["standing"] == "accepted"


def test_an_admin_decides_exactly_the_commit_they_read(world):
    db = world["db"]
    made = submit(world, "feature", "a" * 40)
    with pytest.raises(branch_review.ReviewError) as not_admin:
        branch_review.decide(db, made["id"], user_id=BOB, username="bob", head="a" * 40, decision="approved")
    assert not_admin.value.status == 403
    with pytest.raises(branch_review.ReviewError) as stale:
        branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head="b" * 40, decision="approved")
    assert stale.value.status == 409
    done = branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head="a" * 40, decision="rejected", note="no")
    assert done["standing"] == "rejected" and done["reviewer_name"] == "admin"
    assert not branch_review.accepted_head(db, "work", "main", "a" * 40, 1000.0 + 9 * DAY)
    with pytest.raises(branch_review.ReviewError):
        branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head="a" * 40, decision="approved")


def test_a_moved_branch_is_a_new_change_and_identity_is_never_text(world):
    db = world["db"]
    first = submit(world, "feature", "a" * 40)
    again = submit(world, "feature", "a" * 40, user=BOB, username="bob")
    assert again["id"] == first["id"] and again["owner_name"] == "ann"
    second = submit(world, "feature", "b" * 40)
    assert branch_review.get(db, first["id"])["standing"] == "withdrawn" and second["standing"] == "waiting"
    for bad in ({"user": "1"}, {"user": True}, {"head": "abc"}, {"name": "main"}, {"name": "a..b"}, {"timeout_s": -1}):
        with pytest.raises(branch_review.ReviewError):
            submit(world, bad.get("name", "other"), bad.get("head", "c" * 40), user=bad.get("user", ANN),
                   timeout_s=bad.get("timeout_s", DAY))
    with pytest.raises(branch_review.ReviewError):
        branch_review.submit(db, user_id=ANN, username="ann", repository="elsewhere", branch="x", base="main", head="c" * 40,
                             timeout_s=0, delete_branch=True, known=["work"])


def test_a_merged_branch_is_removed_only_after_the_grace_period(world):
    work, db, policy = world["work"], world["db"], world["policy"]
    merged = branch(world, "done-work")
    run(work, "merge", "-q", "--ff-only", "done-work")
    run(work, "push", "-q", "origin", "main")
    unmerged = branch(world, "in-progress")
    run(work, "branch", "snapshot/keep", "main")
    run(work, "worktree", "add", "-q", "-b", "elsewhere", str(work.parent / "tree"), "main")
    first = actions(branch_gate.clean(policy, db, apply=True, actor=CLEANER, now=5000.0, log=lambda line: None))
    assert first == {"main": "keep", "done-work": "wait", "in-progress": "keep", "snapshot/keep": "keep", "elsewhere": "keep"}
    assert remote_has(world, "done-work") == merged, "nothing is removed the first time it is looked at"
    dry = actions(branch_gate.clean(policy, db, apply=False, now=5000.0 + 15 * DAY, log=lambda line: None))
    assert dry["done-work"] == "would remove" and remote_has(world, "done-work") == merged
    done = branch_gate.clean(policy, db, apply=True, actor=CLEANER, now=5000.0 + 15 * DAY, log=lambda line: None)
    assert actions(done)["done-work"] == "removed" and actions(done)["in-progress"] == "keep"
    assert remote_has(world, "done-work") is None and remote_has(world, "in-progress") == unmerged
    names = run(work, "for-each-ref", "refs/heads", "--format=%(refname:short)").split()
    assert "done-work" not in names and {"in-progress", "snapshot/keep", "elsewhere", "main"} <= set(names)
    assert "checked out" in next(e for e in done if e["branch"] == "elsewhere")["reason"]
    assert remote_has(world, "elsewhere") is None, "it was never pushed, and a checked-out branch is left alone"


def test_an_old_branch_already_in_the_live_source_has_no_deadline_left(world):
    import time
    work, db, policy = world["work"], world["db"], world["policy"]
    merged = branch(world, "long-done")
    run(work, "merge", "-q", "--ff-only", "long-done")
    run(work, "push", "-q", "origin", "main")
    local_only = branch(world, "in-live-only")
    run(work, "merge", "-q", "--ff-only", "in-live-only")          # in what is checked out here, not on the remote
    unmerged = branch(world, "old-but-its-own")
    nobodys = branch(world, "old-and-nobodys")
    reviewed = branch(world, "old-under-review")
    submit(world, "old-under-review", reviewed, timeout_s=30 * DAY, now=time.time())
    held = branch_review.register(db, user_id=ANN, username="ann", repository="work", branch="old-but-its-own", known=["work"])
    assert held["username"] == "ann" and branch_review.branches_of(db, ANN)[0]["branch"] in ("old-but-its-own", "old-under-review")
    with pytest.raises(branch_review.ReviewError) as taken:
        branch_review.register(db, user_id=BOB, username="bob", repository="work", branch="old-but-its-own", known=["work"])
    assert taken.value.status == 409
    fresh = actions(branch_gate.clean(policy, db, apply=True, actor=CLEANER, log=lambda line: None))
    assert fresh["long-done"] == "wait" and fresh["in-live-only"] == "wait", "a recent commit waits out the grace period"
    later = time.time() + 31 * DAY                                  # the same commits, now older than stale_days
    dry = {e["branch"]: e for e in branch_gate.clean(policy, db, apply=False, now=later, log=lambda line: None)}
    assert dry["long-done"]["action"] == "would remove" and "days old" in dry["long-done"]["reason"]
    assert "remote copy would be kept" in dry["in-live-only"]["reason"]
    done = {e["branch"]: e for e in branch_gate.clean(policy, db, apply=True, actor=CLEANER, now=later, log=lambda line: None)}
    assert done["long-done"]["action"] == "removed" and remote_has(world, "long-done") is None
    assert done["in-live-only"]["action"] == "removed" and "remote copy kept" in done["in-live-only"]["reason"]
    assert remote_has(world, "in-live-only") == local_only, "its commits are not on the remote anywhere else"
    assert done["old-but-its-own"]["action"] == "keep" and remote_has(world, "old-but-its-own") == unmerged
    assert "registered to ann" in done["old-but-its-own"]["reason"], "a registered branch lives registered_days"
    assert done["old-and-nobodys"]["action"] == "removed" and "registered to nobody" in done["old-and-nobodys"]["reason"]
    assert remote_has(world, "old-and-nobodys") is None, "a month without an owner and it is gone, here and on the remote"
    assert done["old-under-review"]["action"] == "keep" and done["old-under-review"]["reason"] == "under review"
    names = run(work, "for-each-ref", "refs/heads", "--format=%(refname:short)").split()
    assert "long-done" not in names and "in-live-only" not in names and "old-but-its-own" in names
    assert merged != local_only
    record = db.execute("SELECT head, reason FROM branch_removed WHERE branch = 'old-and-nobodys'").fetchone()
    assert record[0] == nobodys and "registered to nobody" in record[1], "the removal names the commit, so it can be undone"
    year = {e["branch"]: e for e in branch_gate.clean(policy, db, apply=True, actor=CLEANER, now=time.time() + 366 * DAY, log=lambda line: None)}
    assert year["old-but-its-own"]["action"] == "removed" and remote_has(world, "old-but-its-own") is None
    assert branch_review.owner(db, "work", "old-but-its-own") is None


def test_a_branch_that_moved_after_it_was_seen_merged_starts_its_grace_again(world):
    work, db, policy = world["work"], world["db"], world["policy"]
    branch(world, "done-work")
    run(work, "merge", "-q", "--ff-only", "done-work")
    run(work, "push", "-q", "origin", "main")
    branch_gate.clean(policy, db, apply=True, actor=CLEANER, now=5000.0, log=lambda line: None)
    run(work, "checkout", "-q", "done-work")
    commit(work, "more.txt")
    run(work, "checkout", "-q", "main")
    later = actions(branch_gate.clean(policy, db, apply=True, actor=CLEANER, now=5000.0 + 15 * DAY, log=lambda line: None))
    assert later["done-work"] == "keep", "it has a commit of its own again"


def test_an_accepted_change_lands_as_a_fast_forward_and_its_branch_goes(world):
    work, db, policy = world["work"], world["db"], world["policy"]
    head = branch(world, "feature")
    made = submit(world, "feature", head)
    assert branch_gate.land(policy, db, apply=True, now=1000.0 + 60, log=lambda line: None) == [], "still waiting"
    dry = branch_gate.land(policy, db, apply=False, now=1000.0 + DAY, log=lambda line: None)
    assert dry[0]["action"] == "would land" and remote_has(world, "main") != head
    done = branch_gate.land(policy, db, apply=True, now=1000.0 + DAY, log=lambda line: None)
    assert done[0]["action"] == "landed" and remote_has(world, "main") == head
    assert remote_has(world, "feature") is None
    assert "feature" not in run(work, "for-each-ref", "refs/heads", "--format=%(refname:short)").split()
    record = branch_review.get(db, made["id"])
    assert record["standing"] == "landed" and "removed on the remote" in record["landed_detail"]
    assert branch_gate.land(policy, db, apply=True, now=1000.0 + 2 * DAY, log=lambda line: None) == []


def test_a_kept_branch_stays_and_is_never_cleaned(world):
    db, policy = world["db"], world["policy"]
    head = branch(world, "feature")
    made = submit(world, "feature", head, delete_branch=False, timeout_s=0)
    done = branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None)
    assert done[0]["action"] == "landed" and remote_has(world, "feature") == head
    assert "kept" in branch_review.get(db, made["id"])["landed_detail"]
    for now in (2000.0, 2000.0 + 99 * DAY):
        assert actions(branch_gate.clean(policy, db, apply=True, actor=CLEANER, now=now, log=lambda line: None))["feature"] == "keep"
    assert remote_has(world, "feature") == head


def test_a_change_that_is_not_a_fast_forward_or_has_moved_is_held(world):
    work, db, policy = world["work"], world["db"], world["policy"]
    head = branch(world, "feature", file="shared.txt")
    commit(work, "shared.txt", "main's own text")         # the default branch changed the same file meanwhile
    run(work, "push", "-q", "origin", "main")
    submit(world, "feature", head, timeout_s=0)
    held = branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None)
    assert held[0]["action"] == "held" and "not a fast-forward" in held[0]["reason"]
    assert "conflict in shared.txt" in held[0]["reason"], "the hold names the conflicted file"
    assert remote_has(world, "feature") == head and remote_has(world, "main") != head
    other = branch(world, "second", push=True)
    submit(world, "second", "f" * 40, timeout_s=0)
    held = {e["branch"]: e for e in branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None)}
    assert held["second"]["action"] == "held" and "not at the reviewed commit" in held["second"]["reason"]
    assert remote_has(world, "second") == other


def test_the_push_check_lets_a_default_branch_move_only_to_a_reviewed_commit(world):
    db, policy = world["db"], world["policy"]
    head = branch(world, "feature")
    line = f"refs/heads/main {head} refs/heads/main {'1' * 40}"
    assert branch_gate.check_push(policy, db, "work", [line], 1000.0)
    assert branch_gate.check_push(policy, db, "work", [f"refs/heads/feature {head} refs/heads/feature {'0' * 40}"], 1000.0) == []
    assert branch_gate.check_push(policy, db, "work", [f"(delete) {'0' * 40} refs/heads/main {head}"], 1000.0)
    made = submit(world, "feature", head)
    assert branch_gate.check_push(policy, db, "work", [line], 1000.0 + 60), "still waiting"
    branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head=head, decision="approved")
    assert branch_gate.check_push(policy, db, "work", [line], 1000.0 + 60) == []


def test_the_installed_hook_refuses_a_real_push_until_the_review_accepts(world):
    work, db, policy = world["work"], world["db"], world["policy"]
    assert branch_gate.install_hooks(policy, world["policy_file"], world["db_file"], log=lambda line: None) == [("work", "installed")]
    assert branch_gate.repository_of(policy, work) == "work"
    head = commit(work, "direct.txt")
    refused = subprocess.run(["git", "-C", str(work), "push", "origin", "main"], capture_output=True, text=True)
    assert refused.returncode != 0 and "has no accepted review" in refused.stderr
    assert remote_has(world, "main") != head
    run(work, "push", "-q", "origin", "main:feature")
    made = submit(world, "feature", head)
    branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head=head, decision="approved")
    done = branch_gate.land(policy, db, apply=True, log=lambda line: None)
    assert done[0]["action"] == "landed" and remote_has(world, "main") == head
    hook = work / ".git" / "hooks" / "pre-push"
    hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    assert branch_gate.install_hooks(policy, world["policy_file"], world["db_file"], log=lambda line: None)[0][1].startswith("left alone")
    hook.write_text(branch_gate.hook_text(world["policy_file"], world["db_file"]), encoding="utf-8")
    assert branch_gate.install_hooks(policy, world["policy_file"], world["db_file"], remove=True, log=lambda line: None) == [("work", "removed")]
    assert not hook.exists()


def test_command_line_reports_without_applying(world, capsys):
    head = branch(world, "feature")
    base = ["--policy", str(world["policy_file"]), "--db", str(world["db_file"])]
    assert branch_gate.main(base + ["submit", "work", "feature", "--as", "ann", "--timeout-hours", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["head"] == head
    assert branch_gate.main(base + ["land"]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"applied": False, "count": 1, "remote_skipped": 0, "by_action": {"would land": 1}}
    assert remote_has(world, "feature") == head
    assert branch_gate.main(base + ["submit", "work", "feature", "--as", "nobody"]) == 2
    assert branch_gate.main(base + ["status"]) == 0
    assert "accepted" in capsys.readouterr().out


class Handler:
    """The parts of the server's request handler the reviews route uses."""

    def __init__(self, path, user=None, username=None, capabilities=("dev_ui",), body=None):
        from types import SimpleNamespace
        self.path, self._body, self.sent = path, body, None
        self._who = SimpleNamespace(user_id=user, username=username)
        self._capabilities = set(capabilities)
        self.headers = {"Content-Type": "application/json"}

    def _principal(self):
        return self._who

    def _caps(self):
        return self._capabilities

    def _body_json(self, limit):
        return self._body

    def _json(self, document, status=200):
        self.sent = (int(status), json.loads(json.dumps(document)))


def test_reviews_over_rest_take_identity_from_the_session_only(world):
    policy, db_file = world["policy"], world["db_file"]

    def ask(method, path, **kw):
        handler = Handler(path, **kw)
        branch_review.http_route(handler, path.split("?")[0], method, policy=policy, accounts_db=db_file)
        return handler.sent

    head = "a" * 40
    standing = f"/api/reviews/standing?repository=work&head={head}"
    status, answer = ask("GET", standing)
    assert status == 200 and answer["accepted"] is False and answer["lock"] == "enforce", "open: no account"
    assert "reviews_checkout repository=work" in answer["advice"] and "speaktome_mcp.api" in answer["advice"]
    assert len(answer["advice"].splitlines()) <= 7, "the lock explains itself in a few lines"
    status, mine = ask("POST", "/api/reviews/checkout", user=ANN, username="ann", body={"repository": "work", "branch": "feature"})
    assert status == 200 and mine["branch"]["username"] == "ann" and mine["base"] == "main" and len(mine["steps"]) == 4
    assert ask("POST", "/api/reviews/checkout", user=BOB, username="bob", body={"repository": "work", "branch": "feature"})[0] == 409
    assert ask("GET", "/api/reviews/standing?repository=work&head=abc")[0] == 400
    assert ask("GET", "/api/reviews")[0] == 401
    assert ask("GET", "/api/reviews", user=ANN, username="ann", capabilities=())[0] == 403
    status, made = ask("POST", "/api/reviews", user=ANN, username="ann",
                       body={"repository": "work", "branch": "feature", "head": head, "user_id": ADMIN, "username": "admin"})
    review = made["review"]
    assert status == 200 and review["owner_name"] == "ann" and review["standing"] == "waiting" and review["delete_branch"] is True
    assert ask("POST", "/api/reviews/remark", user=ANN, username="ann", body={"id": review["id"], "verdict": "agree"})[0] == 403
    assert ask("POST", "/api/reviews/decide", user=BOB, username="bob",
               body={"id": review["id"], "head": head, "decision": "approved"})[0] == 403
    assert ask("GET", standing)[1]["accepted"] is False
    status, done = ask("POST", "/api/reviews/decide", user=ADMIN, username="admin",
                       body={"id": review["id"], "head": head, "decision": "approved", "note": "read it"})
    assert status == 200 and done["review"]["standing"] == "approved"
    assert ask("GET", standing)[1]["accepted"] is True and ask("GET", standing)[1]["advice"] == ""
    listed = ask("GET", "/api/reviews", user=BOB, username="bob")[1]
    assert listed["repositories"] == {"work": "main"} and listed["reviews"][0]["id"] == review["id"]
    assert listed["your_branches"] == [] and ask("GET", "/api/reviews", user=ANN, username="ann")[1]["your_branches"][0]["branch"] == "feature"
    assert ask("POST", "/api/reviews", user=ANN, username="ann", body={"repository": "nowhere", "branch": "x", "head": head})[0] == 404
    assert ask("POST", "/api/reviews/nothing", user=ANN, username="ann", body={})[0] == 404


def test_any_reviewer_reads_exactly_the_change_a_review_names_and_git_is_not_changed(world):
    policy, db_file, work = world["policy"], world["db_file"], world["work"]
    head = branch(world, "feature", "feature.txt")
    review = submit(world, "feature", head)
    commit(work, "later.txt")                    # main moves on; the diff still starts at the merge base
    refs_before = run(work, "for-each-ref")

    def ask(path, **kw):
        handler = Handler(path, **kw)
        branch_review.http_route(handler, path.split("?")[0], "GET", policy=policy, accounts_db=db_file)
        return handler.sent

    url = f"/api/reviews/diff?id={review['id']}"
    assert ask(url)[0] == 401
    assert ask(url, user=BOB, username="bob", capabilities=())[0] == 403
    status, answer = ask(url, user=BOB, username="bob")
    assert status == 200 and answer["head"] == head and answer["truncated"] is False and answer["branch"] == "feature"
    assert "feature.txt" in answer["diff"] and "later.txt" not in answer["diff"] and "base.txt" not in answer["diff"]
    status, summary = ask(url + "&stat=1", user=BOB, username="bob")
    assert status == 200 and summary["stat"] is True and "1 file changed" in summary["diff"]
    status, other = ask(url + "&path=base.txt", user=BOB, username="bob")
    assert status == 200 and other["diff"] == ""
    for bad in ("../x", "/x", "C:/x", "a/../../x"):
        assert ask(url + "&path=" + bad, user=BOB, username="bob")[0] == 400, bad
    assert ask("/api/reviews/diff?id=nothing", user=BOB, username="bob")[0] == 404
    assert run(work, "for-each-ref") == refs_before, "reading a diff changes no ref"


def test_the_task_worker_offers_land_and_clean_and_reports_while_apply_is_off(world):
    from types import SimpleNamespace
    from meowdoku import scheduled_tasks
    head = branch(world, "feature")
    submit(world, "feature", head, timeout_s=0)
    cron_host = SimpleNamespace(DONE=2, UNCHANGED=3)
    table = scheduled_tasks.handlers(cron_host, branches={"policy": world["policy_file"], "accounts_db": world["db_file"],
                                                         "module": branch_gate})
    assert set(table) == {"reviews.land", "branches.clean", "core.index"} <= set(scheduled_tasks.PREFIX_TASKS["cron"])
    status, said, detail = table["reviews.land"]({})
    assert status == 3 and said == "1 would land" and detail[0]["branch"] == "feature" and remote_has(world, "feature") == head
    status, said, detail = table["branches.clean"]({})
    assert status == 3 and detail == []


def test_the_mock_lock_says_what_it_would_refuse_and_lets_the_push_through(world, capfd):
    work, policy = world["work"], dict(world["policy"], lock="mock")
    world["policy_file"].write_text(json.dumps(policy), encoding="utf-8")
    branch_gate.install_hooks(policy, world["policy_file"], world["db_file"], log=lambda line: None)
    head = commit(work, "direct.txt")
    pushed = subprocess.run(["git", "-C", str(work), "push", "origin", "main"], capture_output=True, text=True)
    assert pushed.returncode == 0 and remote_has(world, "main") == head
    assert "would be refused" in pushed.stderr and "mock: allowed this time" in pushed.stderr
    assert "reviews_checkout repository=work" in pushed.stderr and "reviews_submit" in pushed.stderr


def test_a_remote_rule_against_deletion_is_asked_first_and_the_skip_is_reported(world, monkeypatch):
    import time
    work, db, policy = world["work"], world["db"], world["policy"]
    assert branch_gate.github_slug(work) is None and branch_gate.deletion_forbidden(work, "origin", "x") is None, "not GitHub: nothing to ask"
    merged = branch(world, "ruled")
    run(work, "merge", "-q", "--ff-only", "ruled")
    run(work, "push", "-q", "origin", "main")
    asked = []

    def rules(slug, name):
        asked.append((slug, name))
        return [{"type": "deletion", "ruleset_id": 7}, {"type": "non_fast_forward", "ruleset_id": 7}] if name == "ruled" else []

    monkeypatch.setattr(branch_gate, "github_slug", lambda path, remote="origin": "owner/name")
    monkeypatch.setattr(branch_gate, "github_rules", rules)
    later = time.time() + 31 * DAY
    dry = {e["branch"]: e for e in branch_gate.clean(policy, db, apply=False, now=later, log=lambda line: None)}
    assert dry["ruled"]["action"] == "would remove" and "ruleset 7" in dry["ruled"]["remote_skipped"]
    done = {e["branch"]: e for e in branch_gate.clean(policy, db, apply=True, actor=CLEANER, now=later, log=lambda line: None)}
    assert done["ruled"]["action"] == "removed" and "forbids deleting it" in done["ruled"]["remote_skipped"]
    assert remote_has(world, "ruled") == merged, "the remote copy is left where the rule forbids removing it"
    assert "ruled" not in run(work, "for-each-ref", "refs/heads", "--format=%(refname:short)").split()
    assert ("owner/name", "ruled") in asked
    monkeypatch.setattr(branch_gate, "github_rules", lambda slug, name: None)
    assert branch_gate.deletion_forbidden(work, "origin", "anything") is None, "no answer is not a refusal"


def test_side_worktrees_leave_this_computer_with_a_notice_when_nothing_would_be_lost(world):
    import time
    work, db, policy = world["work"], world["db"], world["policy"]
    trees = work.parent / "trees"
    heads = {}
    for name in ("pushed", "dirty", "unpushed"):
        run(work, "worktree", "add", "-q", "-b", name, str(trees / name), "main")
        heads[name] = commit(trees / name, f"{name}.txt")
    run(work, "push", "-q", "origin", "pushed", "dirty")
    (trees / "dirty" / "scratch.txt").write_text("not committed", encoding="utf-8")
    run(work, "worktree", "add", "-q", "--detach", str(trees / "detached"), "main")
    today = {e["branch"]: e for e in branch_gate.clean_worktrees(policy, db, apply=True, actor=CLEANER, log=lambda line: None)}
    assert {e["action"] for e in today.values()} == {"keep"} and "used within" in today["pushed"]["reason"]
    later = time.time() + 2 * DAY
    import os
    for name in ("index", "HEAD", "logs/HEAD"):      # Git's housekeeping rewrites these; that is not use
        target = Path(run(trees / "pushed", "rev-parse", "--absolute-git-dir")) / name
        if target.exists():
            os.utime(target, (later, later))
    dry = {e["branch"]: e["action"] for e in branch_gate.clean_worktrees(policy, db, apply=False, now=later, log=lambda line: None)}
    assert dry["pushed"] == "would remove" and (trees / "pushed").is_dir()
    done = {e["branch"]: e for e in branch_gate.clean_worktrees(policy, db, apply=True, actor=CLEANER, now=later, log=lambda line: None)}
    assert done["pushed"]["action"] == "removed" and not (trees / "pushed").exists()
    assert remote_has(world, "pushed") == heads["pushed"], "the remote keeps the branch"
    assert "pushed" not in run(work, "for-each-ref", "refs/heads", "--format=%(refname:short)").split()
    assert done["dirty"]["action"] == "keep" and "uncommitted" in done["dirty"]["reason"] and (trees / "dirty" / "scratch.txt").exists()
    assert done["unpushed"]["action"] == "keep" and "not on the remote" in done["unpushed"]["reason"]
    detached = next(e for name, e in done.items() if name.startswith("(detached"))
    assert detached["action"] == "removed" and not (trees / "detached").exists()
    notice = db.execute("SELECT head, reason FROM branch_removed WHERE branch = 'pushed'").fetchone()
    assert notice[0] == heads["pushed"] and "origin/pushed" in notice[1] and str(trees / "pushed").replace("\\", "/") in notice[1].replace("\\", "/")
    assert (work / "base.txt").exists(), "the repository's own checkout is never touched"


def test_only_the_cleanup_account_removes_from_the_core_and_it_signs_the_notice(world):
    import time
    work, db, policy = world["work"], world["db"], world["policy"]
    merged = branch(world, "finished")
    run(work, "merge", "-q", "--ff-only", "finished")
    run(work, "push", "-q", "origin", "main")
    later = time.time() + 31 * DAY
    for actor in (None, "admin", "ann", "svc-task-worker"):
        with pytest.raises(branch_gate.GateError) as refused:
            branch_gate.clean(policy, db, apply=True, actor=actor, now=later, log=lambda line: None)
        assert CLEANER in str(refused.value)
        with pytest.raises(branch_gate.GateError):
            branch_gate.clean_worktrees(policy, db, apply=True, actor=actor, now=later, log=lambda line: None)
    assert remote_has(world, "finished") == merged, "a refused run removed nothing"
    looked = actions(branch_gate.clean(policy, db, apply=False, actor="ann", now=later, log=lambda line: None))
    assert looked["finished"] == "would remove", "anyone may look"
    db.execute("DELETE FROM account_roles WHERE user_id = 9")
    with pytest.raises(branch_gate.GateError) as missing:
        branch_gate.clean(policy, db, apply=True, actor=CLEANER, now=later, log=lambda line: None)
    assert "does not exist as a service account" in str(missing.value)
    db.execute("INSERT INTO account_roles VALUES (9, 'service')")
    done = actions(branch_gate.clean(policy, db, apply=True, actor=CLEANER, now=later, log=lambda line: None))
    assert done["finished"] == "removed" and remote_has(world, "finished") is None
    notice = branch_review.removed(db)[0]
    assert notice["branch"] == "finished" and notice["head"] == merged and notice["removed_by"] == CLEANER


def test_improper_saves_are_noticed_and_nothing_is_removed(world):
    work, policy = world["work"], world["policy"]
    (work / "base.txt").write_text("edited in place", encoding="utf-8")
    (work / "scratch.bin").write_bytes(b"x" * 2048)
    (work / "note.txt").write_text("left behind", encoding="utf-8")
    found = branch_gate.improper_saves(policy, large_bytes=1024)[0]
    assert found["repository"] == "work" and found["branch"] == "main" and found["changed"] == ["base.txt"]
    assert sorted(found["untracked"]) == ["note.txt", "scratch.bin"]
    assert found["large_untracked"] == [{"file": "scratch.bin", "bytes": 2048}]
    assert (work / "scratch.bin").exists() and (work / "note.txt").exists()


def test_a_policy_written_for_a_newer_version_is_still_read(world):
    newer = json.loads(world["policy_file"].read_text(encoding="utf-8"))
    newer["a_key_from_the_future"] = True
    world["policy_file"].write_text(json.dumps(newer), encoding="utf-8")
    read = branch_gate.load_policy(world["policy_file"])
    assert read["unknown"] == ["a_key_from_the_future"] and read["repositories"] and "a_key_from_the_future" not in read


def test_branches_closed_out_of_a_bundle_are_removed_by_the_cleaner_as_their_closer_decided(world):
    from meowdoku import review_bundles
    work, db, policy = world["work"], world["db"], world["policy"]
    trees = work.parent / "trees"
    heads = {}
    for name in ("dead", "gone", "kept"):
        run(work, "worktree", "add", "-q", "-b", name, str(trees / name), "main")
        heads[name] = commit(trees / name, f"{name}.txt")
        run(work, "push", "-q", "origin", name)
        branch_review.register(db, user_id=ANN, username="ann", repository="work", branch=name, known=["work"], now=10.0)
    unpushed = commit(trees / "dead", "unpushed.txt")                 # a commit only this computer has
    (trees / "dead" / "scratch.txt").write_text("uncommitted in dead", encoding="utf-8")
    (trees / "gone" / "scratch.txt").write_text("uncommitted in gone", encoding="utf-8")
    db.execute("CREATE TABLE checkouts (repository TEXT, branch TEXT, username TEXT, base TEXT, created_at REAL, path TEXT)")
    db.execute("INSERT INTO checkouts VALUES ('work', 'dead', 'ann', 'main', 10.0, ?)", (str(trees / "dead"),))
    made = review_bundles.flag(db, user_id=ADMIN, username="admin", repository="work", branches=["dead", "gone", "kept"],
                               reason="old work", known=["work"], now=20.0)["bundle"]
    review_bundles.close(db, made["id"], "dead", user_id=ADMIN, username="admin", reason="abandoned on purpose",
                         remove=True, work="archive", now=30.0)
    review_bundles.close(db, made["id"], "gone", user_id=ADMIN, username="admin", reason="a dead end",
                         remove=True, work="discard", now=30.0)
    review_bundles.close(db, made["id"], "kept", user_id=ADMIN, username="admin", reason="needs a continuation report",
                         now=30.0)
    dry = {e["branch"]: e for e in branch_gate.carry_closures(policy, db, apply=False, log=lambda line: None)}
    assert set(dry) == {"dead", "gone"} and dry["dead"]["action"] == "would remove"
    assert (trees / "dead").exists()
    with pytest.raises(branch_gate.GateError, match="only"):
        branch_gate.carry_closures(policy, db, apply=True, actor="ann", log=lambda line: None)
    done = {e["branch"]: e for e in branch_gate.carry_closures(policy, db, apply=True, actor=CLEANER, log=lambda line: None)}
    assert done["dead"]["action"] == "removed" and done["gone"]["action"] == "removed"
    assert not (trees / "dead").exists() and not (trees / "gone").exists() and (trees / "kept").exists()
    assert remote_has(world, "dead") is None and remote_has(world, "gone") is None and remote_has(world, "kept")
    assert not run(work, "branch", "--list", "dead") and not run(work, "branch", "--list", "gone")
    archived = remote_has(world, "archive/dead")
    assert archived and run(world["remote"], "merge-base", "--is-ancestor", unpushed, archived) == ""
    assert "scratch.txt" in run(world["remote"], "show", "--stat", "--format=", archived)
    assert remote_has(world, "archive/gone") is None
    assert "discarded" in done["gone"]["reason"] and "central checkout closed" in done["dead"]["reason"]
    assert db.execute("SELECT COUNT(*) FROM checkouts").fetchone()[0] == 0
    notices = {n["branch"]: n for n in branch_review.removed(db)}
    assert notices["dead"]["removed_by"] == CLEANER and "abandoned on purpose" in notices["dead"]["reason"]
    assert notices["dead"]["head"] == archived
    assert branch_review.owner(db, "work", "dead") is None and branch_review.owner(db, "work", "kept") is not None
    assert review_bundles.removals_pending(db) == []
    assert branch_gate.carry_closures(policy, db, apply=True, actor=CLEANER, log=lambda line: None) == []


def test_a_branch_deleted_outside_any_bundle_is_removed_by_the_cleaner(world):
    from meowdoku import review_bundles
    work, db, policy = world["work"], world["db"], world["policy"]
    trees = work.parent / "trees"
    run(work, "worktree", "add", "-q", "-b", "stale", str(trees / "stale"), "main")
    head = commit(trees / "stale", "stale.txt")
    run(work, "push", "-q", "origin", "stale")
    branch_review.register(db, user_id=ANN, username="ann", repository="work", branch="stale", known=["work"], now=10.0)
    review_bundles.delete_branch(db, user_id=ADMIN, username="admin", repository="work", branch="stale",
                                 reason="already landed", work="archive", known=["work"], now=20.0)
    done = {e["branch"]: e for e in branch_gate.carry_closures(policy, db, apply=True, actor=CLEANER, log=lambda line: None)}
    assert done["stale"]["action"] == "removed" and "deleted by admin: already landed" in done["stale"]["reason"]
    assert not (trees / "stale").exists() and remote_has(world, "stale") is None
    assert remote_has(world, "archive/stale") == head
    assert review_bundles.removals_pending(db) == []
    assert "already landed" in {n["branch"]: n for n in branch_review.removed(db)}["stale"]["reason"]


def test_discard_waits_for_the_unregistered_central_folder(world):
    from meowdoku import central_checkout, review_bundles
    work, db, policy = world["work"], world["db"], world["policy"]
    root = work.parent / "checkouts"
    central_checkout.run(db, policy, root, user_id=ANN, username="ann", operation="open",
                         body={"repository": "work", "branch": "ann/stale"})
    folder = Path(db.execute("SELECT path FROM checkouts").fetchone()[0])
    run(work, "worktree", "remove", str(folder))
    folder.mkdir()
    review_bundles.delete_branch(db, user_id=ADMIN, username="admin", repository="work", branch="ann/stale",
                                 reason="finished", work="discard", known=["work"], now=20.0)
    def clean():
        return branch_gate.carry_closures(policy, db, apply=True, actor=CLEANER, log=lambda line: None)[0]
    held = clean()
    assert held["action"] == "keep" and str(folder) in held["reason"]
    assert db.execute("SELECT path FROM checkouts").fetchone()[0] == str(folder)
    folder.rmdir()
    assert clean()["action"] == "removed"
    assert db.execute("SELECT path FROM checkouts").fetchone() is None


def test_a_dirty_worktree_waits_for_a_reviewers_verdict(world):
    import time
    work, db, policy = world["work"], world["db"], world["policy"]
    trees = work.parent / "trees"
    heads = {}
    for name in ("abandoned", "valuable", "undecided", "spared"):
        run(work, "worktree", "add", "-q", "-b", name, str(trees / name), "main")
        heads[name] = commit(trees / name, f"{name}.txt")
        run(work, "push", "-q", "origin", name)
        (trees / name / "scratch.txt").write_text(f"uncommitted in {name}", encoding="utf-8")
    later = time.time() + 2 * DAY
    branch_review.set_verdict(db, trees / "abandoned", "trash", decided_by="admin", note="old probe")
    branch_review.set_verdict(db, trees / "valuable", "archive", decided_by="admin")
    branch_review.set_verdict(db, trees / "spared", "keep", decided_by="admin", note="still in use")
    with pytest.raises(branch_review.ReviewError):
        branch_review.set_verdict(db, trees / "undecided", "burn", decided_by="admin")
    dry = {e["branch"]: e for e in branch_gate.clean_worktrees(policy, db, apply=False, now=later, log=lambda line: None)}
    assert dry["abandoned"]["action"] == "would remove" and dry["valuable"]["action"] == "would remove"
    assert dry["undecided"]["action"] == "keep" and "waiting for a reviewer" in dry["undecided"]["reason"]
    assert dry["spared"]["action"] == "keep" and "still in use" in dry["spared"]["reason"]
    done = {e["branch"]: e for e in branch_gate.clean_worktrees(policy, db, apply=True, actor=CLEANER, now=later, log=lambda line: None)}
    assert done["abandoned"]["action"] == "removed" and not (trees / "abandoned").exists()
    assert "discarded" in done["abandoned"]["reason"] and "reviewed by admin: old probe" in done["abandoned"]["reason"]
    assert remote_has(world, "abandoned") == heads["abandoned"], "only the uncommitted work went; the branch is on the remote"
    assert done["valuable"]["action"] == "removed" and not (trees / "valuable").exists()
    archived = remote_has(world, "valuable")
    assert archived != heads["valuable"] and "scratch.txt" in run(world["remote"], "show", "--stat", "--format=", archived)
    assert (trees / "undecided" / "scratch.txt").exists() and (trees / "spared" / "scratch.txt").exists()
    notices = {n["branch"]: n for n in branch_review.removed(db)}
    assert notices["abandoned"]["removed_by"] == CLEANER and "reviewed by admin" in notices["abandoned"]["reason"]
    assert notices["valuable"]["head"] == archived


def test_the_gate_pushes_a_branch_its_author_never_pushed(world):
    db, policy = world["db"], world["policy"]
    head = branch(world, "local-only", push=False)
    assert remote_has(world, "local-only") is None
    made = submit(world, "local-only", head, timeout_s=0, delete_branch=False)
    dry = branch_gate.land(policy, db, apply=False, now=1000.0, log=lambda line: None)
    assert dry[0]["action"] == "would land" and remote_has(world, "local-only") is None
    done = branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None)
    assert done[0]["action"] == "landed" and remote_has(world, "main") == head and remote_has(world, "local-only") == head
    assert branch_review.owner(db, "work", "local-only")["username"] == "ann", "submitting registers the branch to its author"
    assert branch_review.get(db, made["id"])["standing"] == "landed"


def test_the_shipped_policy_names_real_repositories_and_mocks_the_lock():
    shipped = branch_gate.load_policy(Path(__file__).resolve().parents[1] / "examples" / "meowdoku" / "deploy" / "branch_policy.json")
    assert shipped["lock"] == "mock" and {"turing", "speaktome", "nodus"} <= set(shipped["repositories"])
    assert shipped["unregistered_days"] == 30 and shipped["registered_days"] == 365 and shipped["grace_days"] == 1
    assert shipped["worktree_idle_days"] == 1
    assert branch_gate.protected(shipped, "turing", "main") and branch_gate.protected(shipped, "turing", "snapshot/x")
    assert not branch_gate.protected(shipped, "turing", "codex/anything")


def test_the_notices_of_removal_are_kept_in_git_as_well_as_sql(world):
    import csv
    import time
    work, db = world["work"], world["db"]
    policy = dict(world["policy"], notices_file=str(work / "REMOVAL_NOTICES.csv"))
    merged = branch(world, "finished")
    run(work, "merge", "-q", "--ff-only", "finished")
    run(work, "push", "-q", "origin", "main")
    branch_gate.clean(policy, db, apply=True, actor=CLEANER, now=time.time() + 31 * DAY, log=lambda line: None)
    assert branch_gate.publish_notices(policy, db, commit=False).startswith("1 notices written")
    with open(work / "REMOVAL_NOTICES.csv", encoding="utf-8", newline="") as handle:
        lines = list(csv.reader(handle))
    assert lines[0] == ["removed_at_utc", "repository", "branch", "head", "removed_by", "reason"]
    assert lines[1][1:5] == ["work", "finished", merged, CLEANER] and lines[1][0].endswith("Z")
    policy["lock"] = "mock"
    said = branch_gate.publish_notices(policy, db, commit=True, log=lambda line: None)
    assert said.endswith("committed and pushed")
    assert "Removal notices: 1 records" in run(work, "log", "-1", "--format=%s")
    assert run(world["remote"], "rev-parse", "refs/heads/main") == run(work, "rev-parse", "HEAD"), "the record is on the remote"
    assert branch_gate.publish_notices(policy, db, commit=True, log=lambda line: None).endswith("already recorded in Git")


# ---- the record on GitHub: a pull request per landed review, and each account's declared Git identity ----

def test_a_landing_on_github_opens_a_pull_request_naming_submitter_approver_and_authors(world, monkeypatch):
    db, policy = world["db"], world["policy"]
    calls = []

    def gh(*args):
        calls.append(args)
        if args[:2] == ("pr", "list"):
            return 0, "[]"
        if args[:2] == ("pr", "create"):
            return 0, "https://github.com/owner/work/pull/7"
        return 1, "unexpected"

    monkeypatch.setattr(branch_gate, "github_slug", lambda path, remote="origin": "owner/work")
    branch_review.set_identity(db, user_id=ANN, name="t", email="t@example.invalid", now=1.0)
    head = branch(world, "feature")
    made = submit(world, "feature", head, timeout_s=0)
    branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head=head, decision="approved", note="fine")
    done = branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None, gh=gh)
    assert done[0]["action"] == "landed" and remote_has(world, "main") == head
    create = next(args for args in calls if args[:2] == ("pr", "create"))
    body = create[create.index("--body") + 1]
    assert create[create.index("--head") + 1] == "feature" and create[create.index("--base") + 1] == "main"
    assert "submitted by **ann**, approved by admin" in body and head in body and "- t <t@example.invalid>" in body
    assert "every commit is by ann's declared identity" in body and "Decision note: fine" in body
    detail = branch_review.get(db, made["id"])["landed_detail"]
    assert "https://github.com/owner/work/pull/7" in detail and "every commit is by ann's declared identity" in detail


def test_a_github_that_cannot_answer_never_holds_a_landing_and_an_open_pull_request_is_updated(world, monkeypatch):
    db, policy = world["db"], world["policy"]
    monkeypatch.setattr(branch_gate, "github_slug", lambda path, remote="origin": "owner/work")
    head = branch(world, "feature")
    made = submit(world, "feature", head, timeout_s=0)
    done = branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None, gh=lambda *a: (1, "not logged in"))
    assert done[0]["action"] == "landed" and remote_has(world, "main") == head
    record = branch_review.get(db, made["id"])["landed_detail"]
    assert "no pull request (GitHub did not answer: not logged in)" in record and "ann has declared no Git identity" in record
    edits = []

    def gh(*args):
        edits.append(args)
        return (0, '[{"number": 3, "url": "https://github.com/owner/work/pull/3"}]') if args[1] == "list" else (0, "")

    assert branch_gate.record_pull_request("owner/work", {**branch_review.get(db, made["id"]), "remarks": []}, [], gh=gh) \
        == "https://github.com/owner/work/pull/3"
    assert edits[-1][:3] == ("pr", "edit", "3")


def test_an_account_declares_its_own_git_identity_and_mismatches_are_named(world):
    db = world["db"]
    with pytest.raises(branch_review.ReviewError):
        branch_review.set_identity(db, user_id=ANN, name="a <b>", email="a@b")
    with pytest.raises(branch_review.ReviewError):
        branch_review.set_identity(db, user_id=ANN, name="ann", email="not an address")
    branch_review.set_identity(db, user_id=ANN, name="Ann", email="ann@example.invalid", now=2.0)
    assert branch_review.identity(db, ANN) == {"name": "Ann", "email": "ann@example.invalid", "declared_at": 2.0}
    review = {"owner_id": ANN, "owner_name": "ann"}
    assert branch_review.authorship(db, review, ["Ann <ann@example.invalid>"]) == "every commit is by ann's declared identity"
    assert branch_review.authorship(db, review, ["Albert <albert@example.invalid>"]) == \
        "commits not by ann's declared identity: Albert <albert@example.invalid>"


def test_the_landing_queue_lands_only_what_is_asked_and_keeps_why_the_rest_held(world):
    db, policy = world["db"], world["policy"]
    first = branch(world, "first", file="same.txt")       # both change one file, differently: no merge, the second holds
    run(world["work"], "checkout", "-q", "-b", "second", "main")
    second = commit(world["work"], "same.txt", "the second's own text")
    run(world["work"], "push", "-q", "origin", "second")
    run(world["work"], "checkout", "-q", "main")
    one, two = submit(world, "first", first, timeout_s=0), submit(world, "second", second, timeout_s=0)
    assert [r["id"] for r in branch_review.queue(db, now=1000.0)] == [one["id"], two["id"]]
    done = branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None, only=[two["id"]])
    assert actions(done) == {"second": "landed"} and remote_has(world, "main") == second
    queued = branch_review.queue(db, now=1000.0)
    assert [r["id"] for r in queued] == [one["id"]] and queued[0]["land_tried_at"] is None, "only the asked change was tried"
    done = branch_gate.land(policy, db, apply=True, now=1001.0, log=lambda line: None, only=[one["id"]])
    assert actions(done) == {"first": "held"}
    held = branch_review.queue(db, now=1001.0)[0]
    assert held["land_tried_at"] == 1001.0 and held["land_result"].startswith("held: not a fast-forward of main")
    assert branch_review.get(db, two["id"])["land_result"] is None, "a landed change keeps its landing record, not a hold"


def test_the_queue_columns_are_added_to_a_database_made_before_them(tmp_path):
    db = sqlite3.connect(tmp_path / "old.db", isolation_level=None)
    db.execute(branch_review.DDL[0].replace(", land_tried_at REAL, land_result TEXT", ""))
    branch_review.ensure(db)
    columns = {row[1] for row in db.execute("PRAGMA table_info(branch_reviews)")}
    assert {"land_tried_at", "land_result"} <= columns
    branch_review.ensure(db)                     # idempotent


def test_accepted_queue_timer_reads_the_installed_cron_table(tmp_path):
    table = tmp_path / "cron.table"
    assert branch_review.next_scheduled_landing(table, now=600) is None
    table.write_text("# UTC\nreviews.land */10 * * * * missed=once\n", encoding="utf-8")
    assert branch_review.next_scheduled_landing(table, now=600) == {
        "next_at": 1200, "interval_seconds": 600}
    table.write_text("reviews.land 3 * * * * missed=once\n", encoding="utf-8")
    assert branch_review.next_scheduled_landing(table, now=600) is None


def test_review_window_and_landing_schedule_are_five_minute_batches(world, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "examples" / "meowdoku" / "deploy"
    policy = branch_gate.load_policy(source / "branch_policy.json")
    assert policy["review_timeout_hours"] == branch_gate.DEFAULTS["review_timeout_hours"] == 0.5
    assert branch_review.next_scheduled_landing(source / "cron.table", now=1800) == {
        "next_at": 2100, "interval_seconds": 300}
    first = submit(world, "first", "a" * 40, timeout_s=1800, now=1000)
    second = submit(world, "second", "b" * 40, timeout_s=1800, now=1100)
    assert first["accept_after"] == 2800 and second["accept_after"] == 2900
    assert [r["id"] for r in branch_review.landable(world["db"], 2800)] == [first["id"]]
    assert {r["id"] for r in branch_review.landable(world["db"], 2900)} == {first["id"], second["id"]}

    attempts = []
    monkeypatch.setattr(branch_gate, "_land", lambda *args, **kwargs: attempts.append(kwargs["now"]) or [])
    db = world["db"]
    branch_gate.land(world["policy"], db, apply=True, now=2900, trigger="schedule", log=lambda line: None)
    branch_gate.land(world["policy"], db, apply=True, now=2901, trigger="request", log=lambda line: None)
    branch_gate.land(world["policy"], db, apply=True, now=3200, trigger="schedule", log=lambda line: None)
    assert attempts == [2900, 3200]
    assert [r["started"] for r in branch_review.lander_status(db, now=3200)["recent"]] == [3200, 2900]


def test_land_now_over_rest_is_an_admins_and_asks_the_updater_for_exactly_the_queue(world):
    policy, db_file = world["policy"], world["db_file"]
    head = branch(world, "feature")
    made = submit(world, "feature", head, timeout_s=0)
    asked = []

    def updater(ids):
        asked.append(ids)
        return {"outcome": "done", "status": 2}

    def ask(path, land_request=updater, **kw):
        handler = Handler(path, **kw)
        branch_review.http_route(handler, path, "POST" if "body" in kw else "GET", policy=policy, accounts_db=db_file,
                                 land_request=land_request)
        return handler.sent

    status, listing = ask("/api/reviews", user=ANN, username="ann")
    assert status == 200 and listing["updater"] is True and [r["id"] for r in listing["queue"]] == [made["id"]]
    assert ask("/api/reviews", user=ANN, username="ann", land_request=None)[1]["updater"] is False
    assert ask("/api/reviews/land", user=ANN, username="ann", body={"all": True})[0] == 403, "only an admin lands"
    assert ask("/api/reviews/land", user=ADMIN, username="admin", body={"all": True}, land_request=None)[0] == 503
    assert ask("/api/reviews/land", user=ADMIN, username="admin", body={"ids": ["nope"]})[0] == 409
    assert ask("/api/reviews/land", user=ADMIN, username="admin", body={"ids": []})[0] == 400
    assert asked == [], "nothing refused reached the updater"
    status, answer = ask("/api/reviews/land", user=ADMIN, username="admin", body={"ids": [made["id"]]})
    assert status == 200 and answer == {"asked": [made["id"]], "outcome": {"outcome": "done", "status": 2}}
    status, answer = ask("/api/reviews/land", user=ADMIN, username="admin", body={"all": True})
    assert status == 200 and answer["asked"] == [made["id"]]
    assert asked == [[made["id"]], None], "ids for those, none (the whole queue) for all"


def test_a_one_off_land_request_names_its_reviews_to_the_task_worker(world):
    from types import SimpleNamespace
    from meowdoku import scheduled_tasks
    first, second = branch(world, "first"), branch(world, "second")
    one = submit(world, "first", first, timeout_s=0)
    submit(world, "second", second, timeout_s=0)
    table = scheduled_tasks.handlers(SimpleNamespace(DONE=2, UNCHANGED=3), branches={
        "policy": world["policy_file"], "accounts_db": world["db_file"], "module": branch_gate})
    status, said, detail = table["reviews.land"]({"task": "reviews.land", "reviews": [one["id"]]})
    assert said == "1 would land" and [e["branch"] for e in detail] == ["first"]
    status, said, detail = table["reviews.land"]({"task": "reviews.land"})
    assert said == "2 would land", "a request that names none is the whole queue, as the schedule's"


def test_a_change_already_in_its_base_is_recorded_landed_instead_of_held_for_ever(world):
    work, db, policy = world["work"], world["db"], world["policy"]
    head = branch(world, "feature")
    commit(work, "meanwhile.txt")
    run(work, "merge", "-q", "--no-ff", "-m", "integrate feature", "feature")     # it reached main through another change
    run(work, "push", "-q", "origin", "main")
    made = submit(world, "feature", head, timeout_s=0)
    preview = branch_gate.land(policy, db, apply=False, now=1000.0, log=lambda line: None)
    assert preview[0]["action"] == "would record contained" and branch_review.get(db, made["id"], 1000.0)["standing"] == "accepted"
    done = branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None)
    assert done[0]["action"] == "contained" and "already in main" in done[0]["reason"]
    record = branch_review.get(db, made["id"], 1000.0)
    assert record["standing"] == "landed" and record["landed_detail"].startswith("already in main")
    assert branch_review.queue(db, now=1000.0) == [] and branch_gate.land(policy, db, apply=True, now=1001.0, log=lambda l: None) == []


def test_the_author_withdraws_an_approved_change_before_it_lands_but_not_after(world):
    db, policy = world["db"], world["policy"]
    first, second = branch(world, "first"), branch(world, "second")
    one, two = submit(world, "first", first), submit(world, "second", second)
    for made in (one, two):
        branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head=made["head"], decision="approved")
    with pytest.raises(branch_review.ReviewError):
        branch_review.withdraw(db, one["id"], user_id=BOB)                        # only its author
    assert branch_review.withdraw(db, one["id"], user_id=ANN)["standing"] == "withdrawn", "superseded while waiting to land"
    assert [r["id"] for r in branch_review.queue(db)] == [two["id"]]
    branch_gate.land(policy, db, apply=True, log=lambda line: None)
    with pytest.raises(branch_review.ReviewError, match="before it lands"):
        branch_review.withdraw(db, two["id"], user_id=ANN)


def _with_operator(world):
    world["db"].execute("INSERT INTO users VALUES (4, 'opal')")
    world["db"].execute("INSERT INTO account_roles VALUES (4, 'operator')")
    return 4


def test_an_operator_revokes_an_approval_and_the_change_stops_until_approved_again(world):
    db, policy = world["db"], world["policy"]
    opal = _with_operator(world)
    head = branch(world, "feature")
    made = submit(world, "feature", head, timeout_s=0)
    branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head=head, decision="approved")
    with pytest.raises(branch_review.ReviewError, match="operator or admin"):
        branch_review.revoke(db, made["id"], user_id=BOB, username="bob", reason="no")
    with pytest.raises(branch_review.ReviewError):
        branch_review.revoke(db, made["id"], user_id=opal, username="opal", reason=" ")
    told = branch_review.revoke(db, made["id"], user_id=opal, username="opal", reason="it breaks the paper tests")
    record = told["review"]
    assert record["standing"] == "revoked" and record["revoked_by"] == "opal" and told["tell"] == ["admin", "ann"]
    assert branch_review.queue(db) == [] and branch_gate.land(policy, db, apply=True, log=lambda line: None) == []
    assert not branch_review.accepted_head(db, "work", "main", head), "the push check refuses a revoked change too"
    with pytest.raises(branch_review.ReviewError, match="approved change"):
        branch_review.revoke(db, made["id"], user_id=opal, username="opal", reason="again")
    branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head=head, decision="approved")
    assert branch_review.get(db, made["id"])["standing"] == "approved", "an admin approves it again"


def test_a_changes_thread_is_a_comments_post_and_attention_follows_who_wrote_last(world):
    from meowdoku import comments
    db = world["db"]
    opal = _with_operator(world)
    head = branch(world, "feature")
    made = submit(world, "feature", head)
    branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head=head, decision="approved")
    branch_review.revoke(db, made["id"], user_id=opal, username="opal", reason="conflicts with the gate", now=2000.0)
    waiting = branch_review.attention(db, username="ann", now=2001.0)
    assert [w["id"] for w in waiting] == [made["id"]] and waiting[0]["why"] == "opal revoked its approval: conflicts with the gate"
    assert branch_review.attention(db, username="admin", now=2001.0)[0]["why"].startswith("opal revoked"), "the approver too"
    assert branch_review.attention(db, username="opal", now=2001.0) == [] and branch_review.attention(db, username="bob") == []
    comments.post(db, "review", made["id"], user_id=ANN, username="ann", body="merged main; please look", now=2002.0)
    assert branch_review.attention(db, username="ann", now=2003.0) == []
    assert [w["why"] for w in branch_review.attention(db, username="opal", now=2003.0)] == ["ann wrote in its thread"]
    kind = branch_review.comment_kind()
    bob = {"user_id": BOB, "username": "bob", "caps": frozenset()}
    ann = {"user_id": ANN, "username": "ann", "caps": frozenset()}
    assert kind.may_write(db, ann, made["id"]) is True, "the author keeps the board without dev_ui"
    assert isinstance(kind.may_write(db, bob, made["id"]), str), "a stranger without dev_ui does not"
    assert kind.may_read(db, {**bob, "caps": frozenset({"dev_ui"})}, made["id"]) is True
    assert sorted(kind.tell(db, made["id"], None)) == ["admin", "ann", "opal"]
    with pytest.raises(comments.CommentError):
        kind.may_read(db, ann, "no-such-review")
    for n in range(25):
        comments.post(db, "review", made["id"], user_id=BOB, username="bob", body=f"note {n}", now=2010.0 + n)
    (thread,) = branch_review.threads(db, 20)
    assert len(thread["comments"]) == 20 and thread["comments"][-1]["body"] == "note 24", "the tail, oldest first"


def test_revoke_and_threads_over_rest_and_the_notice_they_send(world):
    from meowdoku import comments
    policy, db_file = world["policy"], world["db_file"]
    opal = _with_operator(world)
    head = branch(world, "feature")
    made = submit(world, "feature", head)
    branch_review.decide(world["db"], made["id"], user_id=ADMIN, username="admin", head=head, decision="approved")
    told = []

    def ask(path, method="GET", route="reviews", **kw):
        handler = Handler(path, **kw)
        if route == "reviews":
            branch_review.http_route(handler, path.split("?")[0], method, policy=policy, accounts_db=db_file,
                                     notify=lambda names, text, review_id: told.append((names, text, review_id)))
        else:
            comments.http_route(handler, path.split("?")[0], method, accounts_db=db_file,
                                kinds={"review": branch_review.comment_kind()},
                                notify=lambda names, text, kind, ref: told.append((names, text, (kind, ref))))
        return handler.sent

    status, answer = ask("/api/reviews/revoke", "POST", user=opal, username="opal", body={"id": made["id"], "reason": "wait"})
    assert status == 200 and answer["review"]["standing"] == "revoked"
    assert told[-1][0] == ["admin", "ann"] and "opal revoked the approval of work feature" in told[-1][1] and told[-1][2] == made["id"]
    status, answer = ask("/api/comments", "POST", route="comments", user=ANN, username="ann", capabilities=(),
                         body={"kind": "review", "ref": made["id"], "body": "fixed"})
    assert status == 200 and answer["told"] == ["admin", "opal"] and told[-1][2] == ("review", made["id"])
    assert "ann wrote in the thread of work feature" in told[-1][1]
    status, answer = ask("/api/reviews/threads?tail=1", user=ANN, username="ann")
    assert status == 200 and answer["tail"] == 1 and [c["body"] for c in answer["threads"][0]["comments"]] == ["fixed"]
    assert ask("/api/reviews/attention", user=opal, username="opal")[1]["attention"][0]["why"] == "ann wrote in its thread"
    assert ask("/api/reviews/threads?tail=nope", user=ANN, username="ann")[0] == 400


def test_a_revoked_change_leaves_the_default_listing_when_read_or_a_week_old_and_is_never_deleted(world):
    db, policy, db_file = world["db"], world["policy"], world["db_file"]
    opal = _with_operator(world)
    one, two = branch(world, "one"), branch(world, "two")
    first, second = submit(world, "one", one), submit(world, "two", two)
    for made, head in ((first, one), (second, two)):
        branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head=head, decision="approved")
    branch_review.revoke(db, first["id"], user_id=opal, username="opal", reason="superseded", now=2000.0)
    branch_review.revoke(db, second["id"], user_id=opal, username="opal", reason="superseded")    # revoked just now
    revoked_at = branch_review.get(db, second["id"])["revoked_at"]
    shown = {r["id"]: r["hidden"] for r in branch_review.listing(db, now=2001.0)}
    assert shown == {first["id"]: False, second["id"]: False}
    with pytest.raises(branch_review.ReviewError, match="author or an admin"):
        branch_review.mark_read(db, first["id"], user_id=BOB, username="bob")
    with pytest.raises(branch_review.ReviewError, match="author or an admin"):
        branch_review.mark_read(db, first["id"], user_id=opal, username="opal")
    assert branch_review.mark_read(db, first["id"], user_id=ANN, username="ann", now=2002.0)["standing"] == "revoked"
    shown = {r["id"]: r["hidden"] for r in branch_review.listing(db, now=2003.0)}
    assert shown == {first["id"]: True, second["id"]: False}, "read by its author: hidden, still listed"
    week = revoked_at + branch_review.REVOKED_SHOWN_S
    assert [r["hidden"] for r in branch_review.listing(db, now=week - 1.0) if r["id"] == second["id"]] == [False]
    assert all(r["hidden"] for r in branch_review.listing(db, now=week)), "a week after its revoke, unread too"

    def ask(path, method="GET", **kw):
        handler = Handler(path, **kw)
        branch_review.http_route(handler, path.split("?")[0], method, policy=policy, accounts_db=db_file)
        return handler.sent

    status, answer = ask("/api/reviews", user=BOB, username="bob")
    assert status == 200 and [r["id"] for r in answer["reviews"]] == [second["id"]] and answer["hidden"] == 1
    status, answer = ask("/api/reviews?all=1", user=BOB, username="bob")
    assert answer["hidden"] == 0 and {r["id"] for r in answer["reviews"]} == {first["id"], second["id"]}
    assert ask("/api/reviews/read", "POST", user=BOB, username="bob", body={"id": second["id"]})[0] == 403
    status, answer = ask("/api/reviews/read", "POST", user=ADMIN, username="admin", body={"id": second["id"]})
    assert status == 200 and answer["review"]["standing"] == "revoked"
    assert ask("/api/reviews", user=BOB, username="bob")[1]["reviews"] == []
    branch_review.decide(db, second["id"], user_id=ADMIN, username="admin", head=two, decision="approved")
    assert ask("/api/reviews/read", "POST", user=ADMIN, username="admin", body={"id": second["id"]})[0] == 409
    assert [r["id"] for r in ask("/api/reviews", user=BOB, username="bob")[1]["reviews"]] == [second["id"]], \
        "approved again: shown, whatever was read before"


def test_each_landing_run_is_recorded_for_the_page_with_its_trigger_and_outcome(world, monkeypatch):
    import time as clock
    from types import SimpleNamespace
    from meowdoku import scheduled_tasks
    db, policy = world["db"], world["policy"]
    assert branch_review.lander_status(db)["last"] is None and branch_review.lander_status(db)["running"] is None
    first = branch(world, "first")
    submit(world, "first", first, timeout_s=0)
    branch_gate.land(policy, db, apply=False, log=lambda line: None)
    assert branch_review.lander_status(db)["last"]["summary"] == "1 would land", "report-only says so"
    branch_gate.land(policy, db, apply=True, log=lambda line: None)
    last = branch_review.lander_status(db)["last"]
    assert last["trigger"] == "cli" and last["landed"] == 1 and last["summary"] == "1 landed" and last["error"] is None
    table = scheduled_tasks.handlers(SimpleNamespace(DONE=2, UNCHANGED=3), branches={
        "policy": world["policy_file"], "accounts_db": world["db_file"], "module": branch_gate})
    table["reviews.land"]({"task": "reviews.land"})
    assert branch_review.lander_status(db)["last"]["trigger"] == "schedule"
    table["reviews.land"]({"task": "reviews.land", "trigger": "request"})
    assert branch_review.lander_status(db)["last"]["trigger"] == "request"

    def broken(*args, **kwargs):
        raise OSError("git is not on PATH")
    monkeypatch.setattr(branch_gate, "_land", broken)
    with pytest.raises(OSError):
        branch_gate.land(policy, db, apply=True, log=lambda line: None)
    assert branch_review.lander_status(db)["last"]["error"] == "OSError: git is not on PATH", "a crash is reported, and still raised"
    run = branch_review.run_started(db, trigger="schedule")
    db.execute("UPDATE branch_land_runs SET started = ? WHERE id = ?", (clock.time() - branch_review.STUCK_AFTER_S - 60, run))
    running = branch_review.lander_status(db)["running"]
    assert running["id"] == run and running["stuck"] is True, "a run that never finishes is reported stuck"

    def ask(path):
        handler = Handler(path, user=ANN, username="ann")
        branch_review.http_route(handler, path, "GET", policy=policy, accounts_db=world["db_file"])
        return handler.sent
    status, answer = ask("/api/reviews")
    assert status == 200 and answer["lander"]["running"]["stuck"] is True and answer["lander"]["last"]["error"]


def test_a_landing_run_fetches_each_repository_once_and_still_lands_a_chain(world, monkeypatch):
    db, policy, work = world["db"], world["policy"], world["work"]
    first = branch(world, "first")
    run(work, "checkout", "-q", "-b", "second", "first")
    second = commit(work, "second.txt")
    run(work, "push", "-q", "origin", "second")
    run(work, "checkout", "-q", "main")
    run(work, "checkout", "-q", "-b", "third", "main")      # third changes first.txt as well, with its own text
    third = commit(work, "first.txt", "third's own text")
    run(work, "push", "-q", "origin", "third")
    run(work, "checkout", "-q", "main")
    for name, head in (("first", first), ("second", second), ("third", third)):
        submit(world, name, head, timeout_s=0)
    fetches = []
    real = branch_gate.git

    def counting(path, *args, **kwargs):
        if args[:1] == ("fetch",):
            fetches.append(path)
        return real(path, *args, **kwargs)
    monkeypatch.setattr(branch_gate, "git", counting)
    done = actions(branch_gate.land(policy, db, apply=True, log=lambda line: None))
    assert len(fetches) == 1, "one fetch for the one repository, not one per change"
    assert done["first"] == "landed" and done["second"] == "landed", "a chain lands in one run: the push moved the tracked base"
    assert done["third"] == "held" and remote_has(world, "main") == second, "third changed first.txt too: held, not merged"


def test_a_worktree_the_cleaner_cannot_read_is_kept_and_never_lets_a_prune_drop_it(world, monkeypatch, tmp_path):
    import shutil
    work, db, policy = world["work"], world["db"], world["policy"]
    branch(world, "theirs")
    branch(world, "gone")
    theirs, gone = tmp_path / "wt-theirs", tmp_path / "wt-gone"
    run(work, "worktree", "add", "-q", str(theirs), "theirs")
    run(work, "worktree", "add", "-q", str(gone), "gone")
    shutil.rmtree(gone)
    assert branch_gate.folder_state(str(theirs)) == "present" and branch_gate.folder_state(str(gone)) == "gone"
    real = branch_gate.folder_state
    monkeypatch.setattr(branch_gate, "folder_state",
                        lambda path: "unreadable" if Path(path).resolve() == theirs.resolve() else real(path))
    done = {Path(e["worktree"]).name: e for e in branch_gate.clean_worktrees(policy, db, apply=True, actor=CLEANER, log=lambda l: None)}
    assert done["wt-theirs"]["action"] == "keep" and "cannot read" in done["wt-theirs"]["reason"]
    assert done["wt-gone"]["action"] == "keep" and "git worktree prune would drop them" in done["wt-gone"]["reason"]
    listed = run(work, "worktree", "list")
    assert "wt-theirs" in listed and "wt-gone" in listed, "nothing was pruned while a worktree could not be read"
    monkeypatch.setattr(branch_gate, "folder_state", real)
    done = {Path(e["worktree"]).name: e for e in branch_gate.clean_worktrees(policy, db, apply=True, actor=CLEANER, log=lambda l: None)}
    assert done["wt-gone"]["action"] == "pruned" and "wt-gone" not in run(work, "worktree", "list")
    assert "wt-theirs" in run(work, "worktree", "list")


def test_an_unreadable_folder_is_never_reported_gone(monkeypatch, tmp_path):
    import os
    folder = tmp_path / "locked"
    folder.mkdir()

    def denied(path, *args, **kwargs):
        raise PermissionError(5, "Access is denied", str(path))
    monkeypatch.setattr(os, "listdir", denied)
    assert branch_gate.folder_state(str(folder)) == "unreadable"
    assert branch_gate.folder_state(str(tmp_path / "nothing")) == "gone"


def parents_of(world, ref):
    return run(world["remote"], "rev-list", "--parents", "-n", "1", ref).split()[1:]


def test_a_change_that_touches_no_file_main_changed_lands_as_a_merge_of_the_reviewed_commit(world):
    work, db, policy = world["work"], world["db"], world["policy"]
    head = branch(world, "feature")                         # adds feature.txt
    before = commit(work, "meanwhile.txt")                  # main moves meanwhile, in another file
    run(work, "push", "-q", "origin", "main")
    made = submit(world, "feature", head, timeout_s=0)
    dry = branch_gate.land(policy, db, apply=False, now=1000.0, log=lambda line: None)
    assert dry[0]["action"] == "would land" and "merged onto main" in dry[0]["reason"]
    done = branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None)
    assert done[0]["action"] == "landed", done[0]["reason"]
    landed = remote_has(world, "main")
    assert landed not in (head, before) and parents_of(world, landed) == [before, head], \
        "a merge whose second parent is exactly the reviewed commit"
    files = set(run(world["remote"], "ls-tree", "--name-only", landed).split())
    assert {"base.txt", "meanwhile.txt", "feature.txt"} <= files
    record = branch_review.get(db, made["id"])
    assert record["standing"] == "landed" and "second parent" in record["landed_detail"]
    assert "SpeakToMe lander" in run(world["remote"], "log", "-1", "--format=%an", landed)


def test_a_change_to_a_file_main_also_changed_lands_when_git_merges_it_cleanly(world):
    work, db, policy = world["work"], world["db"], world["policy"]
    lines = [f"line {n}" for n in range(1, 21)]
    commit(work, "shared.txt", "\n".join(lines) + "\n")
    run(work, "push", "-q", "origin", "main")
    run(work, "checkout", "-q", "-b", "feature", "main")
    head = commit(work, "shared.txt", "\n".join(["feature's top"] + lines[1:]) + "\n")       # the first line
    run(work, "push", "-q", "origin", "feature")
    run(work, "checkout", "-q", "main")
    before = commit(work, "shared.txt", "\n".join(lines[:-1] + ["main's bottom"]) + "\n")   # the last line
    run(work, "push", "-q", "origin", "main")
    made = submit(world, "feature", head, timeout_s=0)
    done = branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None)
    assert done[0]["action"] == "landed", done[0]["reason"]
    landed = remote_has(world, "main")
    assert parents_of(world, landed) == [before, head]
    text = run(world["remote"], "show", f"{landed}:shared.txt").splitlines()
    assert text[0] == "feature's top" and text[-1] == "main's bottom" and text[1:-1] == lines[1:-1]
    assert branch_review.get(db, made["id"])["standing"] == "landed"


def test_the_push_check_accepts_the_landers_merge_and_nothing_dressed_as_one(world):
    work, db, policy = world["work"], world["db"], world["policy"]
    assert branch_gate.install_hooks(policy, world["policy_file"], world["db_file"], log=lambda line: None) == [("work", "installed")]
    head = branch(world, "feature")
    made = submit(world, "feature", head)
    branch_review.decide(db, made["id"], user_id=ADMIN, username="admin", head=head, decision="approved")
    other = branch(world, "elsewhere")
    second = submit(world, "elsewhere", other)
    branch_review.decide(db, second["id"], user_id=ADMIN, username="admin", head=other, decision="approved")
    first = branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None, only=[second["id"]])
    assert actions(first) == {"elsewhere": "landed"}
    tip = remote_has(world, "main")
    done = branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None, only=[made["id"]])
    assert actions(done) == {"feature": "landed"}, done
    merged = remote_has(world, "main")
    assert parents_of(world, merged) == [tip, head], "the installed hook let the lander's merge through"
    run(work, "fetch", "-q", "origin")
    lines = lambda sha: [f"{sha} {sha} refs/heads/main {merged}"]
    tree = run(work, "rev-parse", f"{head}^{{tree}}")
    forged = run(work, "commit-tree", tree, "-p", merged, "-p", head, "-m", "dressed as a landing")
    assert branch_gate.check_push(policy, db, "work", lines(forged), 1000.0, path=work), "a merge with another tree is refused"
    stray = branch(world, "stray")
    unreviewed = run(work, "commit-tree", run(work, "rev-parse", f"{stray}^{{tree}}"), "-p", merged, "-p", stray, "-m", "x")
    assert branch_gate.check_push(policy, db, "work", lines(unreviewed), 1000.0, path=work), "a second parent nobody accepted"
    branch_gate.install_hooks(policy, world["policy_file"], world["db_file"], remove=True, log=lambda line: None)


def submit_with(world, name, head, together, *, user=ANN, username="ann", timeout_s=DAY, now=1000.0):
    return branch_review.submit(world["db"], user_id=user, username=username, repository="work", branch=name, base="main",
                                head=head, timeout_s=timeout_s, delete_branch=True, known=["work"], now=now,
                                together_with=together)


def test_reviews_put_together_land_only_together(world):
    db, policy = world["db"], world["policy"]
    a, b = branch(world, "set-a"), branch(world, "set-b")
    one = submit(world, "set-a", a, timeout_s=0)
    two = submit_with(world, "set-b", b, [one["id"]])
    assert [t["id"] for t in two["together"]] == [one["id"]] and two["together_ready"], "its companion is accepted"
    first = branch_review.get(db, one["id"], 1000.0)
    assert [t["id"] for t in first["together"]] == [two["id"]] and not first["together_ready"], "it waits for set-b"
    assert branch_review.queue(db, now=1000.0) == [], "one is accepted, but its companion still waits"
    line = f"refs/heads/main {a} refs/heads/main {remote_has(world, 'main')}"
    assert branch_gate.check_push(policy, db, "work", [line], 1000.0), "its head is not accepted alone"
    assert branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None) == []
    done = branch_gate.land(policy, db, apply=True, now=1000.0 + DAY, log=lambda line: None, only=[one["id"]])
    assert actions(done) == {"set-a": "landed", "set-b": "landed"}, "asking for one lands its whole set"


def test_a_ready_sets_member_passes_the_push_check_alone(world):
    """Landing together is the lander's coordination: once every member is ready, the push check (one repository, one
    push) accepts each member's head by itself. This is the documented limit, held here so it cannot change unseen."""
    db, policy = world["db"], world["policy"]
    a, b = branch(world, "solo-a"), branch(world, "solo-b")
    one = submit(world, "solo-a", a, timeout_s=0)
    two = submit_with(world, "solo-b", b, [one["id"]], timeout_s=0)
    assert branch_review.get(db, one["id"], 1000.0)["together_ready"] and two["together_ready"]
    line = f"refs/heads/main {a} refs/heads/main {remote_has(world, 'main')}"
    assert branch_gate.check_push(policy, db, "work", [line], 1000.0) == [], "a ready member's head is accepted alone"


def test_a_set_holds_whole_when_one_member_would_not_land(world):
    work, db, policy = world["work"], world["db"], world["policy"]
    good = branch(world, "good")
    clash = branch(world, "clash", file="shared.txt")
    commit(work, "shared.txt", "main's own text")
    run(work, "push", "-q", "origin", "main")
    tip = remote_has(world, "main")
    one = submit(world, "good", good, timeout_s=0)
    submit_with(world, "clash", clash, [one["id"]], timeout_s=0)
    done = {e["branch"]: e for e in branch_gate.land(policy, db, apply=True, now=1000.0, log=lambda line: None)}
    assert done["good"]["action"] == "held" and "held with its set: work clash" in done["good"]["reason"]
    assert done["clash"]["action"] == "held" and remote_has(world, "main") == tip, "nothing of the set landed"


def test_a_resubmitted_branch_keeps_its_place_and_a_withdrawn_one_leaves(world):
    work, db = world["work"], world["db"]
    x, y = branch(world, "x"), branch(world, "y")
    one = submit(world, "x", x)
    submit_with(world, "y", y, [one["id"]])
    run(work, "checkout", "-q", "y")
    moved = commit(work, "y2.txt")
    run(work, "push", "-q", "origin", "y")
    run(work, "checkout", "-q", "main")
    again = submit(world, "y", moved, now=1001.0)
    assert [t["id"] for t in again["together"]] == [one["id"]], "the new review takes the old one's place"
    assert [t["id"] for t in branch_review.get(db, one["id"], 1001.0)["together"]] == [again["id"]]
    branch_review.withdraw(db, again["id"], user_id=ANN)
    assert branch_review.get(db, one["id"], 1001.0)["together"] == [] and branch_review.get(db, one["id"], 1001.0)["together_ready"]
    bobs = submit(world, "z", branch(world, "z"), user=BOB, username="bob")
    with pytest.raises(branch_review.ReviewError):
        submit_with(world, "w", "e" * 40, [bobs["id"]])
    with pytest.raises(branch_review.ReviewError):
        submit_with(world, "w", "e" * 40, ["no-such-review"])
