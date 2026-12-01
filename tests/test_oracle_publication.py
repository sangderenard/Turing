"""Regressions for the Oracle publish/front check, using only temporary configuration and product files."""
import json
import subprocess
from pathlib import Path
import sys

import pytest

LINUX = Path(__file__).resolve().parents[1] / "examples/meowdoku/deploy/linux"
sys.path.insert(0, str(LINUX))
from oracle_site import publication_folder


@pytest.fixture
def site(tmp_path):
    # The installed supervisor lives separately and deliberately runs the publication checkout.
    checkout = tmp_path / "release"
    checkout.mkdir()
    state = tmp_path / "production"
    (state / "sql").mkdir(parents=True)
    (state / "sql/accounts.db").touch()
    web = checkout / "custom web"
    web.mkdir()
    (web / "boards.json").write_text("[]")
    instances = tmp_path / "instances.json"
    spec = {"name": "site", "kind": "meowdoku", "port": 8766, "code_root": "release",
            "args": ["--web-dir=custom web"]}
    instances.write_text(json.dumps([spec]))
    stack = tmp_path / "stack.conf"
    stack.write_text(f'Define SPEAKTOME_STACK_TURING "{tmp_path.as_posix()}"\n'
                     f'Define SPEAKTOME_STACK_STATE "{state.as_posix()}"\n'
                     f'Define SPEAKTOME_STACK_INSTANCES "{instances.as_posix()}"\n')
    front = tmp_path / "front.conf"
    front.write_text('Define SPEAKTOME_SITE_UPSTREAM "http://127.0.0.1:8766"\n')
    return (stack, front, checkout, state), instances, spec, web


def test_separate_release_worktree(site, tmp_path):
    args, instances, spec, web = site
    checkout = args[2]
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "-c", "user.name=test", "-c", "user.email=t@example.invalid",
                    "commit", "-q", "--allow-empty", "-m", "fixture release"], check=True)
    runtime = tmp_path / "active"
    subprocess.run(["git", "-C", str(checkout), "worktree", "add", "--detach", str(runtime)], check=True)
    instances.write_text(json.dumps([dict(spec, code_root=str(runtime), args=["--web-dir", str(web)])]))
    assert publication_folder(*args) == web
    (runtime / "local.py").touch()
    subprocess.run(["git", "-C", str(runtime), "add", "local.py"], check=True)
    with pytest.raises(ValueError, match="tracked edits"):
        publication_folder(*args)


def test_returns_actual_web_dir(site):
    args, _, _, web = site
    assert publication_folder(*args) == web


@pytest.mark.parametrize("overrides", [
    {"code_root": "."}, {"state_dir": "."}, {"accounts_db": "other.db"}, {"enabled": False},
    {"args": ["--web-dir", "missing"]}, {"args": ["--web-dir=custom web", "--port=8767"]},
])
def test_refuses_wrong_runtime_or_missing_products(site, overrides):
    args, instances, spec, _ = site
    instances.write_text(json.dumps([dict(spec, **overrides)]))
    with pytest.raises((ValueError, FileNotFoundError, subprocess.CalledProcessError)):
        publication_folder(*args)
