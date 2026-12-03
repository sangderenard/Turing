"""examples/meowdoku/deploy/apache_supervisor.py: the piped-CustomLog supervisor, over a temp accounts.db and a stand-in child."""
from __future__ import annotations

import json
import importlib.util
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
SUP = ROOT / "examples" / "meowdoku" / "deploy" / "apache_supervisor.py"

from meowdoku import lowering_library as lib  # noqa: E402


def test_hosted_task_follows_supervisor_start_and_stop(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("hosted_task_supervisor", SUP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = tmp_path / "instances.json"
    config.write_text(json.dumps({"hosted_tasks": ["SpeakToMe hosted llama"], "instances": []}))
    assert module.instances_hosted_tasks(config) == ["SpeakToMe hosted llama"]
    supervisor = module.Supervisor(tmp_path / "accounts.db", config, tmp_path / "state")
    supervisor.hosted_tasks = module.instances_hosted_tasks(config)
    calls = []

    def command(argv, **kwargs):
        calls.append(argv)
        return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(module.subprocess, "run", command)
    supervisor.task_action("start")
    supervisor.task_action("stop")
    if os.name == "nt":
        assert calls == [["schtasks.exe", "/Query", "/XML", "/TN", "SpeakToMe hosted llama"],
                         ["schtasks.exe", "/Run", "/TN", "SpeakToMe hosted llama"],
                         ["schtasks.exe", "/End", "/TN", "SpeakToMe hosted llama"]]
    else:
        assert calls == []


def test_hosted_task_timeout_is_logged_and_the_next_task_still_runs(tmp_path, monkeypatch):
    """2026-11-19 22:28: a schtasks timeout escaped task_action and ended the supervisor with every instance."""
    import pytest
    if os.name != "nt":
        pytest.skip("hosted tasks are Windows scheduled tasks")
    spec = importlib.util.spec_from_file_location("hosted_task_timeout_supervisor", SUP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = tmp_path / "instances.json"
    config.write_text(json.dumps({"hosted_tasks": ["first task", "second task"], "instances": []}))
    supervisor = module.Supervisor(tmp_path / "accounts.db", config, tmp_path / "state")
    supervisor.hosted_tasks = module.instances_hosted_tasks(config)
    calls, logged = [], []

    def command(argv, **kwargs):
        calls.append(argv)
        if argv[-1] == "first task":
            raise subprocess.TimeoutExpired(argv, kwargs.get("timeout"))
        return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(module.subprocess, "run", command)
    monkeypatch.setattr(supervisor, "log", logged.append)
    supervisor.task_action("start", quiet=True)
    assert [argv[-1] for argv in calls if "/Run" in argv] == ["first task", "second task"]
    assert any("'first task'" in line and "start" in line and "TimeoutExpired" in line for line in logged)


def test_scheduler_stall_does_not_hold_instance_controls_or_poll(tmp_path, monkeypatch):
    """A pending /Query or /Run cannot pin the manager's one-second loop."""
    import threading
    import pytest
    from meowdoku import instance_control

    if os.name != "nt":
        pytest.skip("hosted tasks are Windows scheduled tasks")
    for delayed_flag in ("/Query", "/Run"):
        spec = importlib.util.spec_from_file_location("hosted_task_latency_supervisor", SUP)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = tmp_path / f"{delayed_flag[1:]}.json"
        config.write_text(json.dumps({"instances": [], "hosted_tasks": ["hosted test"]}))
        db_path = tmp_path / f"{delayed_flag[1:]}.db"
        with sqlite3.connect(db_path, isolation_level=None) as db:
            request_id = instance_control.request(
                db, instance="child", action="restart", user_id=1,
                username="tester", known=["child"], after_jobs=False,
            )["id"]
        supervisor = module.Supervisor(db_path, config, tmp_path / "state")
        entered, release = threading.Event(), threading.Event()
        handled, polled = threading.Event(), threading.Event()
        commands, events, result, logs = [], [], [], []

        class Child:
            def __init__(self, spec, sup):
                self.name, self.state, self.proc, self.spec = "child", "new", None, spec

            def begin(self):
                self.state = "running"

            def poll(self):
                polled.set()

            def force_stop(self):
                self.state = "stopped"
                return "stopped"

            def force_start(self):
                self.state = "running"
                handled.set()
                return "started pid test"

            def request_stop(self):
                self.state = "stopped"

            def finish_stop(self):
                pass

        def command(argv, **kwargs):
            flag = argv[1]
            commands.append(flag)
            events.append(("enter", flag))
            if flag == delayed_flag:
                entered.set()
                release.wait(5)
            events.append(("complete", flag))
            return type("Result", (), {"returncode": 0, "stdout": b"", "stderr": ""})()

        monkeypatch.setattr(module, "load_instances", lambda path: [{"name": "child", "kind": "command"}])
        monkeypatch.setattr(module, "instances_hosted_tasks", lambda path: ["hosted test"])
        monkeypatch.setattr(module, "instances_system_events", lambda path: None)
        monkeypatch.setattr(module, "instances_restart_account", lambda path: (None, ""))
        monkeypatch.setattr(module, "tie_children_to_this_process", lambda: "test job")
        monkeypatch.setattr(module, "Instance", Child)
        monkeypatch.setattr(module.signal, "signal", lambda *args: None)
        monkeypatch.setattr(module.subprocess, "run", command)
        monkeypatch.setattr(module, "HOSTED_CHECK_S", 0.01)
        monkeypatch.setattr(supervisor, "log", logs.append)
        monkeypatch.setattr(supervisor, "reconcile_loans", lambda: None)
        monkeypatch.setattr(supervisor, "announce", lambda item: None)

        def run():
            try:
                result.append(supervisor.run(manage=True, reader_started=True))
            except BaseException as error:
                result.append(error)

        manager = threading.Thread(target=run)
        manager.start()
        try:
            assert entered.wait(1)
            assert handled.wait(3), (result, logs)
            assert polled.wait(1)
            with sqlite3.connect(db_path) as db:
                assert instance_control.get(db, request_id)["state"] == "done"
            assert commands.count(delayed_flag) == 1
            supervisor.stop.set()
            assert "/End" not in commands
        finally:
            release.set()
            supervisor.stop.set()
            manager.join(4)
        assert not manager.is_alive()
        assert result == [0]
        assert commands[-1] == "/End"
        if delayed_flag == "/Query":
            assert "/Run" not in commands
        else:
            assert events.index(("complete", "/Run")) < events.index(("enter", "/End"))
        assert supervisor._hosted_worker is None


def test_hosted_task_worker_reasserts_after_an_unexpected_command_error(tmp_path, monkeypatch):
    import threading

    spec = importlib.util.spec_from_file_location("hosted_task_retry_supervisor", SUP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    supervisor = module.Supervisor(tmp_path / "accounts.db", tmp_path / "instances.json", tmp_path / "state")
    supervisor.hosted_tasks = ["hosted test"]
    monkeypatch.setattr(module, "HOSTED_CHECK_S", 0.01)
    retried = threading.Event()
    actions, logged = [], []

    def command(action, *, quiet=False):
        actions.append((action, quiet))
        if action == "start" and len(actions) == 1:
            raise UnicodeError("unreadable task response")
        if action == "start":
            retried.set()

    monkeypatch.setattr(supervisor, "task_action", command)
    monkeypatch.setattr(supervisor, "log", logged.append)
    supervisor._start_hosted_task_worker()
    try:
        assert retried.wait(1)
    finally:
        supervisor.stop.set()
        supervisor.shutdown()
    assert actions[:2] == [("start", False), ("start", True)]
    assert actions[-1] == ("stop", False)
    assert any("unreadable task response" in line for line in logged)
    assert supervisor._hosted_worker is None


def test_disabled_hosted_task_is_a_state_logged_once(tmp_path, monkeypatch):
    """2026-11-27: a disabled "SpeakToMe gemma" was started and its refusal logged every 30 s all day."""
    import pytest
    if os.name != "nt":
        pytest.skip("hosted tasks are Windows scheduled tasks")
    spec = importlib.util.spec_from_file_location("hosted_task_disabled_supervisor", SUP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = tmp_path / "instances.json"
    config.write_text(json.dumps({"hosted_tasks": ["off task", "broken task"], "instances": []}))
    supervisor = module.Supervisor(tmp_path / "accounts.db", config, tmp_path / "state")
    supervisor.hosted_tasks = module.instances_hosted_tasks(config)
    enabled = {"off task": "false"}
    calls, logged = [], []

    def definition(state):
        return ('<?xml version="1.0" encoding="UTF-16"?><Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/'
                f'task"><Settings><Enabled>{state}</Enabled></Settings></Task>').encode("utf-16")

    def command(argv, **kwargs):
        calls.append(argv)
        name = argv[-1]
        if "/Query" in argv:
            state = enabled.get(name)
            return type("Result", (), {"returncode": 0, "stdout": definition(state) if state else b"", "stderr": b""})()
        if name == "broken task":
            return type("Result", (), {"returncode": 1, "stdout": "", "stderr": "ERROR: refused"})()
        return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(module.subprocess, "run", command)
    monkeypatch.setattr(supervisor, "log", logged.append)
    for _ in range(3):
        supervisor.task_action("start", quiet=True)
    assert not any("/Run" in argv and argv[-1] == "off task" for argv in calls)
    assert sum("'off task' is disabled" in line for line in logged) == 1
    assert sum("'broken task' start failed" in line for line in logged) == 1
    enabled["off task"] = "true"
    supervisor.task_action("start", quiet=True)
    assert sum("'off task' is enabled again" in line for line in logged) == 1
    assert ["schtasks.exe", "/Run", "/TN", "off task"] in calls


def test_undecodable_task_definition_falls_back_to_the_start(tmp_path, monkeypatch):
    """Review 9e08e955 comment 925: a BOM-prefixed definition with a truncated UTF-16 code unit raised
    UnicodeDecodeError out of task_action, so the next hosted task was never started."""
    import pytest
    if os.name != "nt":
        pytest.skip("hosted tasks are Windows scheduled tasks")
    spec = importlib.util.spec_from_file_location("hosted_task_undecodable_supervisor", SUP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = tmp_path / "instances.json"
    config.write_text(json.dumps({"hosted_tasks": ["garbled task", "next task"], "instances": []}))
    supervisor = module.Supervisor(tmp_path / "accounts.db", config, tmp_path / "state")
    supervisor.hosted_tasks = module.instances_hosted_tasks(config)
    calls = []

    def command(argv, **kwargs):
        calls.append(argv)
        if "/Query" in argv and argv[-1] == "garbled task":
            return type("Result", (), {"returncode": 0, "stdout": b"\xff\xfe<\x00T", "stderr": b""})()
        return type("Result", (), {"returncode": 0, "stdout": b"" if "/Query" in argv else "", "stderr": ""})()

    monkeypatch.setattr(module.subprocess, "run", command)
    monkeypatch.setattr(supervisor, "log", lambda line: None)
    supervisor.task_action("start", quiet=True)
    assert [argv[-1] for argv in calls if "/Run" in argv] == ["garbled task", "next task"]


def _tail_supervisor(tmp_path, monkeypatch, cipher_class, lines):
    import io
    spec = importlib.util.spec_from_file_location("tail_survive_supervisor", SUP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = tmp_path / "instances.json"
    config.write_text(json.dumps({"instances": []}))
    supervisor = module.Supervisor(tmp_path / "accounts.db", config, tmp_path / "state")
    monkeypatch.setattr(module, "RecordCipher", cipher_class)
    stdin = io.BytesIO(b"".join(lines))
    monkeypatch.setattr(module.sys, "stdin", type("Stdin", (), {"buffer": stdin})())
    return supervisor, stdin


def test_tail_stdin_setup_failure_is_logged_and_stdin_is_drained(tmp_path, monkeypatch):
    """Ticket f62934c8 hazard 2: a RecordCipher failure must not leave Apache's pipe unread."""
    class Broken:
        def __init__(self, *args, **kwargs):
            raise OSError("records key unreadable")

    lines = [f"GET /x{i} 200\n".encode() for i in range(5)]
    supervisor, stdin = _tail_supervisor(tmp_path, monkeypatch, Broken, lines)
    supervisor.tail_stdin()                       # returns at EOF instead of raising
    assert stdin.tell() == len(b"".join(lines))   # every line was read, so httpd could not block
    assert supervisor.stop.is_set()
    text = (supervisor.log_dir / "apache-supervisor.log").read_text(encoding="utf-8")
    assert "ACCESS LOG FAILED" in text and "records key unreadable" in text
    assert "5 line(s) drained unrecorded after the failure, up to EOF" in text
    assert "not the total loss" in text


def test_tail_stdin_seal_failure_mid_stream_keeps_draining(tmp_path, monkeypatch):
    class SealFails:
        def __init__(self, *args, **kwargs):
            self.calls = 0

        def migrate(self, path):
            pass

        def seal(self, data):
            self.calls += 1
            if self.calls > 1:
                raise OSError("disk full")
            return data

    lines = [f"GET /distinct-{i} 200\n".encode() for i in range(6)]
    supervisor, stdin = _tail_supervisor(tmp_path, monkeypatch, SealFails, lines)
    supervisor.tail_stdin()
    assert stdin.tell() == len(b"".join(lines))
    assert supervisor.stop.is_set()
    text = (supervisor.log_dir / "apache-supervisor.log").read_text(encoding="utf-8")
    assert "ACCESS LOG FAILED" in text and "disk full" in text
    assert "drained unrecorded after the failure, up to EOF" in text


class _BrokenCipher:
    def __init__(self, *args, **kwargs):
        raise OSError("records key unreadable")


def test_tail_stdin_drains_even_when_stderr_is_broken(tmp_path, monkeypatch):
    """Review a5e4ae0f (codex): Supervisor.log printed to stderr unguarded, so a broken stderr raised in the failure
    handler before the drain began, and Apache's pipe went unread again."""
    class BrokenStderr:
        def write(self, *args):
            raise OSError("stderr closed")

        def flush(self):
            raise OSError("stderr closed")

    lines = [f"GET /s{i} 200\n".encode() for i in range(4)]
    supervisor, stdin = _tail_supervisor(tmp_path, monkeypatch, _BrokenCipher, lines)
    monkeypatch.setattr(sys, "stderr", BrokenStderr())
    supervisor.tail_stdin()
    assert stdin.tell() == len(b"".join(lines))
    assert supervisor.stop.is_set()
    text = (supervisor.log_dir / "apache-supervisor.log").read_text(encoding="utf-8")
    assert "ACCESS LOG FAILED" in text and "4 line(s) drained unrecorded after the failure, up to EOF" in text


def test_tail_stdin_drain_read_error_reports_partial_count_without_eof(tmp_path, monkeypatch):
    """Review a5e4ae0f (codex): a read error during the drain must not be reported as EOF."""
    supervisor, _ = _tail_supervisor(tmp_path, monkeypatch, _BrokenCipher, [])

    class OneLineThenFails:
        def __init__(self):
            self.reads = 0

        def readline(self):
            self.reads += 1
            if self.reads == 1:
                return b"GET /only 200\n"
            raise OSError("pipe broken")

    stdin = OneLineThenFails()
    monkeypatch.setattr(sys, "stdin", type("Stdin", (), {"buffer": stdin})())
    supervisor.tail_stdin()                       # returns instead of raising
    assert supervisor.stop.is_set()
    text = (supervisor.log_dir / "apache-supervisor.log").read_text(encoding="utf-8")
    assert "stdin drain failed too" in text and "pipe broken" in text
    assert "1 line(s) drained unrecorded after the failure before the read error, EOF not reached" in text
    assert "up to EOF" not in text


_APPENDER = r'''
import importlib.util, sys
spec = importlib.util.spec_from_file_location("appender_supervisor", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
tag, count = sys.argv[3], int(sys.argv[4])
with open(sys.argv[2], "ab") as out, module.AccessAppendLock(sys.argv[2] + ".lock", print) as lock:
    for i in range(count):
        lock.append(out, b"".join((f"{tag}{i:05d}:" + tag * 4000 + "\n").encode() for _ in range(3)))
'''


def test_access_append_lock_keeps_two_processes_records_whole(tmp_path):
    """Ticket f62934c8 hazard 3: the manager and the log-sink supervisor both append to apache-access.log."""
    target = tmp_path / "apache-access.log"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "examples")])}
    procs = [subprocess.Popen([sys.executable, "-c", _APPENDER, str(SUP), str(target), tag, "200"], env=env)
             for tag in ("A", "B")]
    assert [p.wait(timeout=120) for p in procs] == [0, 0]
    lines = target.read_bytes().split(b"\n")
    assert lines[-1] == b""
    lines = lines[:-1]
    assert len(lines) == 2 * 200 * 3
    for line in lines:
        tag = line[:1].decode()
        assert line == f"{line[:6].decode()}:".encode() + tag.encode() * 4000
    for k in range(0, len(lines), 3):  # each append's three records stay together (review f70723f0, codex)
        assert len({line[:6] for line in lines[k:k + 3]}) == 1, lines[k][:6]
    for tag in ("A", "B"):         # and each writer's appends keep their order
        seen = [line[:6] for line in lines if line[:1] == tag.encode()]
        assert seen == [f"{tag}{i:05d}".encode() for i in range(200) for _ in range(3)]


def test_access_append_lock_never_blocks_the_drain(tmp_path, monkeypatch):
    """A lock another handle holds past WAIT_S: the append is still written, and the unlocked write is logged."""
    spec = importlib.util.spec_from_file_location("append_timeout_supervisor", SUP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lock_path, target, said = tmp_path / "access.log.lock", tmp_path / "access.log", []
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    with module.AccessAppendLock(lock_path, said.append) as holder:
        assert holder._lock()
        with open(target, "ab") as out, module.AccessAppendLock(lock_path, said.append, clock=lambda: now[0],
                                                                 sleep=sleep) as waiter:
            waiter.append(out, b"record\n")
            assert waiter.unlocked == 1
        holder._unlock()
    assert target.read_bytes() == b"record\n"
    assert now[0] >= module.AccessAppendLock.WAIT_S
    assert any("WITHOUT the lock" in text for text in said)


def _spec(child_code, **extra):
    return {"name": "standin", "kind": "command", "port": None, "route": "", "bind": "127.0.0.1",
            "account": "svc-standin", "args": [sys.executable, "-c", child_code], "leases": extra.get("leases", [])}


def _setup(tmp_path, spec):
    db, state, inst = tmp_path / "accounts.db", tmp_path / "state", tmp_path / "instances.json"
    inst.write_text(json.dumps([spec]), encoding="utf-8")
    return db, state, inst


def _cmd(db, state, inst, *more):
    return [sys.executable, str(SUP), "--db", str(db), "--instances", str(inst), "--state-dir", str(state), *more]


def _rows(db, sql, args=()):
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, args)]
    finally:
        conn.close()


def _wait(pred, timeout=40.0):
    end = time.time() + timeout
    while time.time() < end:
        try:
            got = pred()
        except sqlite3.Error:
            got = None
        if got:
            return got
        time.sleep(0.25)
    raise AssertionError("timed out waiting")


def _library(db):
    product = Path(db).parent / "tiny.c"
    product.write_text("int f(void){return 1;}\n", encoding="utf-8")
    sha = lib.store_blob(db, product)
    lib.register(db, lib.ProductRecord(core_id="core-x", family="fam", name="tiny", backend="c", entry="f", api_path="x.api",
                                       verdict="built", product_path=str(product), product_sha256=sha))
    return sha


def test_dry_run_prints_plan_and_changes_nothing(tmp_path):
    db, state, inst = _setup(tmp_path, _spec("pass"))
    out = subprocess.run(_cmd(db, state, inst, "--once", "--dry-run"), capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    plan = json.loads(out.stdout)
    assert plan["instances"][0]["name"] == "standin" and plan["instances"][0]["account"] == "svc-standin"
    assert plan["instances"][0]["command"][1] == "-c"
    assert not db.exists()


def test_shipped_instances_dry_run_lists_all():
    out = subprocess.run([sys.executable, str(SUP), "--once", "--dry-run"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    names = [i["name"] for i in json.loads(out.stdout)["instances"]]
    assert names == ["meowdoku-a", "meowdoku-dev", "nodus-messenger", "nodus-ui-mirror", "nodus-training", "nodus-training-ui-mirror", "task-worker", "udp-router", "udp-router-radio", "mail", "relay", "link-broker"]


def test_lifecycle_account_lease_stdin_eof(tmp_path):
    db, state, inst = _setup(tmp_path, _spec("print('hello', flush=True)\nimport time\ntime.sleep(120)",
                                             leases=[{"purpose": ["fam", "tiny"], "capabilities": ["c"], "prefer": []}]))
    sha = _library(db)
    proc = subprocess.Popen(_cmd(db, state, inst), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        proc.stdin.write(b'127.0.0.1 - - [x] "GET / HTTP/1.1" 200 1\n')
        proc.stdin.flush()
        row = _wait(lambda: next((r for r in _rows(db, "SELECT * FROM service_instances") if r["state"] == "running"), None))
        assert row["pid"] and row["kind"] == "command" and row["supervisor_pid"] == proc.pid
        user = _rows(db, "SELECT u.id, r.role FROM users u JOIN account_roles r ON r.user_id = u.id WHERE u.username = 'svc-standin'")
        assert user and user[0]["role"] == "service" and row["account_user_id"] == user[0]["id"]
        assert _rows(db, "SELECT instance FROM account_instances WHERE user_id = ?", (user[0]["id"],))[0]["instance"] == "standin"
        leases = _rows(db, "SELECT * FROM instance_leases WHERE name = 'standin'")
        assert len(leases) == 1 and leases[0]["product_sha256"] == sha
        open_leases = _rows(db, "SELECT account_key, returned FROM lowering_leases")
        assert open_leases == [{"account_key": f"account:{user[0]['id']}", "returned": None}]
        logs = list((state / "logs").glob("standin-*.log"))
        assert logs and "hello" in logs[0].read_text(encoding="utf-8")
        from meowdoku.secure_records import RecordCipher
        access = state / "logs" / "apache-access.log"
        assert _wait(lambda: access.exists() and access.stat().st_size > 0)
        assert b"GET /" not in access.read_bytes()
        assert b"GET /" in RecordCipher(state / "secrets" / "records.key").open(access.read_bytes().splitlines()[0])
        proc.stdin.close()                                   # what Apache does at shutdown
        assert proc.wait(timeout=45) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close(); proc.stderr.close()
    final = _rows(db, "SELECT * FROM service_instances")[0]
    assert final["state"] == "stopped" and final["pid"] is None and final["stopped"]
    assert _rows(db, "SELECT returned FROM lowering_leases")[0]["returned"] is not None
    status = subprocess.run(_cmd(db, state, inst, "--status"), capture_output=True, text=True, timeout=60)
    assert json.loads(status.stdout)[0]["state"] == "stopped"


def test_restart_on_crash_once(tmp_path):
    marker = (tmp_path / "ran-once").as_posix()
    code = (f"import os,sys,time\nm={marker!r}\n"
            "if not os.path.exists(m):\n    open(m,'w').close(); sys.exit(3)\n"
            "print('second run', flush=True); time.sleep(120)")
    db, state, inst = _setup(tmp_path, _spec(code))
    proc = subprocess.Popen(_cmd(db, state, inst), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        row = _wait(lambda: next((r for r in _rows(db, "SELECT * FROM service_instances")
                                  if r["state"] == "running" and r["restarts"] >= 1), None), timeout=45)
        assert row["restarts"] == 1 and row["pid"]
        proc.stdin.close()
        assert proc.wait(timeout=45) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close(); proc.stderr.close()
    assert _rows(db, "SELECT state FROM service_instances")[0]["state"] == "stopped"


def test_instance_env_reaches_only_its_child(tmp_path):
    seen = (tmp_path / "seen.json").as_posix()
    code = (f"import json,os,time\njson.dump({{k: os.environ.get(k) for k in ('NODUS_EXEC_ROWS', 'OTHER', 'FROM_FILE', 'MISSING')}}, open({seen!r}, 'w'))\n"
            "time.sleep(120)")
    secret = tmp_path / "token.txt"
    secret.write_text("value-from-a-file\n", encoding="utf-8")
    spec = dict(_spec(code), env={"NODUS_EXEC_ROWS": "C:/declared/rows.txt", "OTHER": 7},
                env_files={"FROM_FILE": str(secret), "MISSING": str(tmp_path / "absent.txt")})
    db, state, inst = _setup(tmp_path, spec)
    proc = subprocess.Popen(_cmd(db, state, inst), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        got = _wait(lambda: json.loads(Path(seen).read_text(encoding="utf-8")) if Path(seen).exists() else None)
        assert got == {"NODUS_EXEC_ROWS": "C:/declared/rows.txt", "OTHER": "7", "FROM_FILE": "value-from-a-file", "MISSING": None}
        log = (state / "logs" / "apache-supervisor.log").read_text(encoding="utf-8")
        assert "env_files MISSING" in log and "value-from-a-file" not in log      # the value itself is never logged
        proc.stdin.close()
        assert proc.wait(timeout=45) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close(); proc.stderr.close()


def test_code_root_and_speaktome_root_reach_only_their_child(tmp_path):
    tree, speaktome = tmp_path / "dev-turing", tmp_path / "dev-speaktome"
    tree.mkdir()
    (speaktome / "speaktome_api").mkdir(parents=True)
    (speaktome / "speaktome_api" / "__init__.py").write_text("", encoding="utf-8")
    seen = (tmp_path / "seen.json").as_posix()
    code = (f"import json,os,time\njson.dump({{'cwd': os.getcwd(), 'repo': os.environ.get('SPEAKTOME_REPO')}}, open({seen!r}, 'w'))\n"
            "time.sleep(120)")
    spec = dict(_spec(code), code_root=str(tree), speaktome_root=str(speaktome))
    db, state, inst = _setup(tmp_path, spec)
    proc = subprocess.Popen(_cmd(db, state, inst), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        got = _wait(lambda: json.loads(Path(seen).read_text(encoding="utf-8")) if Path(seen).exists() else None)
        assert Path(got["cwd"]).resolve() == tree.resolve() and Path(got["repo"]).resolve() == speaktome.resolve()
        proc.stdin.close()
        assert proc.wait(timeout=45) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close(); proc.stderr.close()


def test_a_missing_or_wrong_code_root_is_skipped_never_replaced(tmp_path):
    tree = tmp_path / "dev-turing"
    (tree / "examples" / "meowdoku").mkdir(parents=True)
    (tree / "examples" / "meowdoku" / "server.py").write_text("", encoding="utf-8")
    inst = _dev_pair(tmp_path)
    data = json.loads(inst.read_text(encoding="utf-8"))
    data["instances"][1]["code_root"] = str(tree)
    inst.write_text(json.dumps(data), encoding="utf-8")
    plan = _plan(tmp_path, inst)
    assert plan["m-dev"]["code_root"] == str(tree) and plan["m-dev"]["command"] is not None
    assert plan["m-a"]["code_root"] is None, "an instance without code_root keeps the supervisor's own tree"
    for wrong, reason in ((tmp_path / "absent", "code_root not found"), (tmp_path, "code_root has no examples/meowdoku/server.py")):
        data["instances"][1]["code_root"] = str(wrong)
        inst.write_text(json.dumps(data), encoding="utf-8")
        assert _plan(tmp_path, inst)["m-dev"]["skipped"].startswith(reason)
    data["instances"][1].update(code_root=str(tree), speaktome_root=str(tmp_path / "absent"))
    inst.write_text(json.dumps(data), encoding="utf-8")
    assert _plan(tmp_path, inst)["m-dev"]["skipped"].startswith("speaktome_root has no speaktome_api package")


def test_instance_python_field_selects_interpreter(tmp_path):
    spec = {"name": "pyinst", "kind": "meowdoku", "python": sys.executable, "port": 8999, "route": "", "bind": "127.0.0.1",
            "account": "svc-pyinst", "args": [], "leases": []}
    db, state, inst = _setup(tmp_path, spec)
    out = subprocess.run(_cmd(db, state, inst, "--once", "--dry-run"), capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    command = json.loads(out.stdout)["instances"][0]["command"]
    assert command[0] == sys.executable


_NODUS_STUB = """import json, os, sys, time
open(sys.argv[0] + '.argv', 'w').write(json.dumps(sys.argv[1:]))
tok = sys.argv[sys.argv.index('--console-token-file') + 1]
open(sys.argv[0] + '.tokseen', 'w').write(str(os.path.exists(tok)))
print(json.dumps({"canvas": sys.argv[sys.argv.index('--canvas') + 1], "contract_ports": [], "console_port": 47699, "pid": os.getpid()}), flush=True)
time.sleep(120)
"""


def test_nodus_console_token_port_and_cleanup(tmp_path):
    tool = tmp_path / "stub_canvas.py"
    tool.write_text(_NODUS_STUB, encoding="utf-8")
    canvas = tmp_path / "x.canvas"
    canvas.write_text("canvas", encoding="utf-8")
    spec = {"name": "nodus-stub", "kind": "nodus", "port": None, "route": "", "bind": "127.0.0.1", "account": "svc-nodus-stub",
            "args": [], "leases": [], "python": sys.executable,
            "nodus": {"tool": str(tool), "canvas": str(canvas), "acquire": [], "rate": 1, "console_port": 0}}
    db, state, inst = _setup(tmp_path, spec)
    token = state / "run" / "console" / "nodus-stub.console.secret"      # --state-dir is the state root
    plan = subprocess.run(_cmd(db, state, inst, "--once", "--dry-run"), capture_output=True, text=True, timeout=60)
    command = json.loads(plan.stdout)["instances"][0]["command"]
    assert command[command.index("--console-port") + 1] == "0" and command[command.index("--console-token-file") + 1] == str(token)
    proc = subprocess.Popen(_cmd(db, state, inst), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        row = _wait(lambda: next((r for r in _rows(db, "SELECT * FROM service_instances") if r["state"] == "running"), None))
        assert row["console_port"] == 47699
        assert token.exists() and len(token.read_text(encoding="utf-8")) >= 32
        argv = json.loads(Path(str(tool) + ".argv").read_text(encoding="utf-8"))
        assert "--console-port" in argv and argv[argv.index("--console-token-file") + 1] == str(token)
        assert Path(str(tool) + ".tokseen").read_text(encoding="utf-8") == "True"   # the file existed before the host started
        status = subprocess.run(_cmd(db, state, inst, "--status"), capture_output=True, text=True, timeout=60)
        assert json.loads(status.stdout)[0]["console_port"] == 47699
        proc.stdin.close()
        assert proc.wait(timeout=45) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close(); proc.stderr.close()
    assert not token.exists()
    assert _rows(db, "SELECT console_port, state FROM service_instances")[0] == {"console_port": None, "state": "stopped"}


def test_nodus_native_host_command(tmp_path):
    """"native": true runs the native Nodus host directly (no Python), offscreen unless "window": true, with run_canvas's
    arguments (nodus docs/NODUS_NATIVE_HOST_PLAN_2026-11-23.md, stage D)."""
    tool = tmp_path / "frontend_shell.exe"
    tool.write_bytes(b"")
    canvas = tmp_path / "x.canvas"
    canvas.write_text("canvas", encoding="utf-8")
    spec = {"name": "nodus-native", "kind": "nodus", "port": None, "route": "", "bind": "127.0.0.1", "account": "svc-nodus-native",
            "args": ["--cron", "cron:7201:jobs"], "leases": [], "python": sys.executable,
            "nodus": {"tool": str(tool), "native": True, "canvas": str(canvas), "acquire": ["cron:4:36000"], "rate": 60,
                      "console_port": 0, "link_route_map": "C:/routes/link.map"}}
    db, state, inst = _setup(tmp_path, spec)
    plan = subprocess.run(_cmd(db, state, inst, "--once", "--dry-run"), capture_output=True, text=True, timeout=60)
    command = json.loads(plan.stdout)["instances"][0]["command"]
    assert command[0] == str(tool) and sys.executable not in command
    assert command[1:5] == ["--canvas", str(canvas), "--rate", "60"]
    assert "--offscreen" in command and command[command.index("--link-route-map") + 1] == "C:/routes/link.map"
    assert command[command.index("--acquire") + 1] == "cron:4:36000" and command[-2:] == ["--cron", "cron:7201:jobs"]
    assert "--console-port" in command and "--console-token-file" in command
    spec["nodus"]["window"] = True
    inst.write_text(json.dumps([spec]), encoding="utf-8")
    plan = subprocess.run(_cmd(db, state, inst, "--once", "--dry-run"), capture_output=True, text=True, timeout=60)
    assert "--offscreen" not in json.loads(plan.stdout)["instances"][0]["command"]


def test_console_port_column_added_to_old_table(tmp_path):
    db = tmp_path / "accounts.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE service_instances (name TEXT PRIMARY KEY, kind TEXT NOT NULL, port INTEGER, route TEXT, "
                 "account_user_id INTEGER NOT NULL, pid INTEGER, state TEXT NOT NULL, started REAL, stopped REAL, "
                 "restarts INTEGER NOT NULL DEFAULT 0, supervisor_pid INTEGER)")
    conn.commit(); conn.close()
    for _ in range(2):                                    # idempotent
        out = subprocess.run([sys.executable, str(SUP), "--db", str(db), "--status"], capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr
    assert "console_port" in {r["name"] for r in _rows(db, "PRAGMA table_info(service_instances)")}


_NODUS_CONTRACT_STUB = """import json, os, sys, time
print(json.dumps({"canvas": sys.argv[sys.argv.index('--canvas') + 1],
                  "contract_ports": [{"prefix": "py.stub", "capacity": 4, "listen_port": 47777}], "pid": os.getpid()}), flush=True)
time.sleep(120)
"""

_ARGV_RECORDER = "import json, sys, time\nopen(sys.argv[1], 'w').write(json.dumps(sys.argv[2:]))\nprint('up', flush=True)\ntime.sleep(120)\n"


def test_federation_from_hands_contract_port_and_canvas_to_dependent(tmp_path):
    tool = tmp_path / "stub_contract_canvas.py"
    tool.write_text(_NODUS_CONTRACT_STUB, encoding="utf-8")
    canvas = tmp_path / "x.canvas"
    canvas.write_text("canvas", encoding="utf-8")
    recorder, record = tmp_path / "recorder.py", tmp_path / "argv.json"
    recorder.write_text(_ARGV_RECORDER, encoding="utf-8")
    nodus = {"name": "nodus-stub", "kind": "nodus", "port": None, "route": "", "bind": "127.0.0.1", "account": "svc-nodus-stub",
             "args": [], "leases": [], "python": sys.executable,
             "nodus": {"tool": str(tool), "canvas": str(canvas), "acquire": [], "rate": 1}}
    dependent = {"name": "meow-stub", "kind": "command", "port": None, "route": "", "bind": "127.0.0.1", "account": "svc-meow-stub",
                 "args": [sys.executable, str(recorder), str(record)], "leases": [], "federation_from": "nodus-stub",
                 "mail_prefix": "py.stub"}
    db, state, inst = tmp_path / "accounts.db", tmp_path / "state", tmp_path / "instances.json"
    inst.write_text(json.dumps([dependent, nodus]), encoding="utf-8")      # dependent listed first: the supervisor starts the source first
    proc = subprocess.Popen(_cmd(db, state, inst), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait(lambda: len([r for r in _rows(db, "SELECT * FROM service_instances") if r["state"] == "running"]) == 2, timeout=60)
        argv = json.loads(record.read_text(encoding="utf-8"))
        assert argv[argv.index("--federation-port") + 1] == "47777"
        assert argv[argv.index("--federation-canvas") + 1] == str(canvas)
        assert argv[argv.index("--mail-port") + 1] == "47777"            # [MAIL] the declared mail table's port
        row = _rows(db, "SELECT contract_prefix, contract_port FROM service_instances WHERE name = 'nodus-stub'")[0]
        assert row == {"contract_prefix": "py.stub", "contract_port": 47777}
        status = subprocess.run(_cmd(db, state, inst, "--status"), capture_output=True, text=True, timeout=60)
        assert {r["name"]: r["contract_port"] for r in json.loads(status.stdout)}["nodus-stub"] == 47777
        proc.stdin.close()
        assert proc.wait(timeout=45) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close(); proc.stderr.close()
    assert _rows(db, "SELECT contract_port FROM service_instances WHERE name = 'nodus-stub'")[0]["contract_port"] is None


def test_an_instance_declaring_system_events_is_handed_the_updaters_task_port(tmp_path):
    """[REVIEWS] the landing queue's "land now": the web server asks the declared system_events prefix for a task."""
    tool = tmp_path / "stub_contract_canvas.py"
    tool.write_text(_NODUS_CONTRACT_STUB, encoding="utf-8")
    canvas = tmp_path / "x.canvas"
    canvas.write_text("canvas", encoding="utf-8")
    recorder, record, quiet, record_quiet = tmp_path / "recorder.py", tmp_path / "argv.json", tmp_path / "quiet.py", tmp_path / "quiet.json"
    recorder.write_text(_ARGV_RECORDER, encoding="utf-8")
    quiet.write_text(_ARGV_RECORDER, encoding="utf-8")
    nodus = {"name": "nodus-stub", "kind": "nodus", "port": None, "route": "", "bind": "127.0.0.1", "account": "svc-nodus-stub",
             "args": [], "leases": [], "python": sys.executable,
             "nodus": {"tool": str(tool), "canvas": str(canvas), "acquire": [], "rate": 1}}
    asking = {"name": "meow-stub", "kind": "command", "port": None, "route": "", "bind": "127.0.0.1", "account": "svc-meow-stub",
              "args": [sys.executable, str(recorder), str(record)], "leases": [], "federation_from": "nodus-stub", "system_events": True}
    other = {**asking, "name": "meow-other", "account": "svc-meow-other", "args": [sys.executable, str(quiet), str(record_quiet)]}
    del other["system_events"]
    jobs = tmp_path / "jobs"
    db, state, inst = tmp_path / "accounts.db", tmp_path / "state", tmp_path / "instances.json"
    inst.write_text(json.dumps({"instances": [asking, other, nodus], "system_events": {
        "from": "nodus-stub", "prefix": "py.stub", "jobs_dir": str(jobs), "engine_id": 7202}}), encoding="utf-8")
    proc = subprocess.Popen(_cmd(db, state, inst), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait(lambda: len([r for r in _rows(db, "SELECT * FROM service_instances") if r["state"] == "running"]) == 3, timeout=60)
        argv = json.loads(record.read_text(encoding="utf-8"))
        assert argv[argv.index("--task-port") + 1] == "47777" and argv[argv.index("--task-jobs-dir") + 1] == str(jobs)
        assert "--task-port" not in json.loads(record_quiet.read_text(encoding="utf-8")), "only a declaring instance asks"
        proc.stdin.close()
        assert proc.wait(timeout=45) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close(); proc.stderr.close()


def _dev_pair(tmp_path, dev_enabled=True):
    def spec(name, route, site, **extra):
        return {"name": name, "kind": "meowdoku", "port": 59001 if site == "stable" else 59002, "route": route, "site": site, "bind": "127.0.0.1",
                "account": f"svc-{name}", "args": [], "leases": [], **extra}
    inst = tmp_path / "instances.json"
    inst.write_text(json.dumps({"state_dir": str(tmp_path / "root"), "instances": [
        spec("m-a", "a", "stable"), spec("m-dev", "b", "dev", state_dir=str(tmp_path / "devroot"), enabled=dev_enabled)]}), encoding="utf-8")
    return inst


def _plan(tmp_path, inst):
    out = subprocess.run([sys.executable, str(SUP), "--db", str(tmp_path / "a.db"), "--instances", str(inst), "--once", "--dry-run"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return {i["name"]: i for i in json.loads(out.stdout)["instances"]}


def test_per_instance_state_dir_reaches_only_that_child_and_routes_are_passed(tmp_path):
    plan = _plan(tmp_path, _dev_pair(tmp_path))
    a, dev = plan["m-a"]["command"], plan["m-dev"]["command"]
    assert a[a.index("--state-dir") + 1] == str(tmp_path / "root")
    assert dev[dev.index("--state-dir") + 1] == str(tmp_path / "devroot")
    assert "--accounts-db" not in a
    assert dev[dev.index("--accounts-db") + 1] == str(tmp_path / "devroot" / "sql" / "accounts.db")
    assert str(tmp_path / "a.db") not in dev
    for cmd in (a, dev):
        assert cmd[cmd.index("--routes") + 1] == "a,b"
        assert cmd[cmd.index("--stable-route") + 1] == "a" and cmd[cmd.index("--dev-route") + 1] == "b"
    assert not (tmp_path / "devroot").exists() and not (tmp_path / "a.db").exists()          # dry-run creates nothing


def test_dev_accounts_db_is_explicit_and_cannot_select_live(tmp_path):
    inst = _dev_pair(tmp_path)
    data = json.loads(inst.read_text(encoding="utf-8"))
    isolated = tmp_path / "redacted" / "sql" / "accounts.db"
    data["instances"][1]["accounts_db"] = str(isolated)
    inst.write_text(json.dumps(data), encoding="utf-8")
    plan = _plan(tmp_path, inst)
    dev = plan["m-dev"]["command"]
    assert dev[dev.index("--accounts-db") + 1] == str(isolated)
    data["instances"][1]["accounts_db"] = str(tmp_path / "a.db")
    inst.write_text(json.dumps(data), encoding="utf-8")
    plan = _plan(tmp_path, inst)
    assert plan["m-dev"]["command"] is None
    assert "must differ" in plan["m-dev"]["skipped"]


def test_disabled_instance_is_skipped_and_contributes_no_route(tmp_path):
    plan = _plan(tmp_path, _dev_pair(tmp_path, dev_enabled=False))
    assert plan["m-dev"]["skipped"] == "disabled (enabled: false)" and plan["m-dev"]["command"] is None
    a = plan["m-a"]["command"]
    assert a[a.index("--routes") + 1] == "a" and "--dev-route" not in a


def _alive(pid) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, timeout=30).stdout
        return str(pid) in out.split()
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_instances_end_when_the_supervisor_is_killed(tmp_path):
    """A supervisor ended abruptly (no shutdown, as a service stop does) takes its instances with it: they are in its
    kill-on-close job, so nothing is left holding their ports for the next supervisor."""
    spec = {"name": "sleeper", "kind": "command", "port": None, "route": "", "bind": "127.0.0.1", "account": "svc-sleeper",
            "args": [sys.executable, "-c", "import time\nprint('up', flush=True)\ntime.sleep(120)"], "leases": []}
    db, state, inst = _setup(tmp_path, spec)
    proc = subprocess.Popen(_cmd(db, state, inst), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        row = _wait(lambda: next((r for r in _rows(db, "SELECT * FROM service_instances") if r["state"] == "running" and r["pid"]), None))
        child = int(row["pid"])
        assert _alive(child)
        proc.kill()                                   # TerminateProcess: the supervisor's shutdown never runs
        proc.wait(timeout=30)
        if os.name == "nt":
            assert _wait(lambda: not _alive(child), timeout=20), "the instance outlived its supervisor"
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close(); proc.stderr.close()
