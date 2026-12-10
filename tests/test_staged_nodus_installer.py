"""Disposable installation-failure controls for Install-StagedNodus.ps1."""
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

INSTALLER = Path(__file__).resolve().parents[1] / "examples/meowdoku/deploy/Install-StagedNodus.ps1"
APACHE = Path(__file__).resolve().parents[1] / "examples/meowdoku/deploy/Apache-Service.ps1"
REPLACED = "nodus_headless.dll"
ADDED = "canvas_tables.dll"
OLD = b"original native binary"
NEW = b"staged native binary"
ADDED_BYTES = b"staged added binary"


def _fixture(tmp_path):
    state = tmp_path / "state"
    live = tmp_path / "live"
    tree = state / "products" / "nodus-staged" / "service"
    record = tree / "fixture-record"
    files = record / "files"
    live.mkdir()
    files.mkdir(parents=True)
    (live / REPLACED).write_bytes(OLD)
    (files / REPLACED).write_bytes(NEW)
    (files / ADDED).write_bytes(ADDED_BYTES)
    stage = {
        "commit": "a" * 40,
        "live_dir": str(live),
        "files": [
            {"name": REPLACED, "sha256": hashlib.sha256(NEW).hexdigest().upper()},
            {"name": ADDED, "sha256": hashlib.sha256(ADDED_BYTES).hexdigest().upper()},
        ],
    }
    (record / "stage.json").write_text(json.dumps(stage), encoding="utf-8")
    pointers = {
        "next.json": b'{ "record": "fixture-record" }\n',
        "current.json": b'{ "record": "older-record" }\n',
        "previous.json": b'{ "record": "oldest-record" }\n',
    }
    for name, content in pointers.items():
        (tree / name).write_bytes(content)
    return state, live, tree, record, pointers


def _run(script, state):
    # The service Python process does not enable module autoload in its child
    # Windows PowerShell; import the stock hash cmdlet before running the script.
    quote = lambda path: "'" + str(path).replace("'", "''") + "'"
    command = ("Import-Module Microsoft.PowerShell.Utility; & " + quote(script)
               + " -Tree service -StateDir " + quote(state) + "; exit $LASTEXITCODE")
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
         "-Command", command],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=30, check=False,
    )


@pytest.mark.parametrize("line", [
    "        [ordered]@{ installed_at = (Get-Date).ToString('o'); replaced = $replaced; added = $added }",
    "        Move-Item -LiteralPath $pointer -Destination $current -Force",
    "                        Copy-Item -LiteralPath $target -Destination $pendingBackup",
])
def test_failed_install_restores_live_and_pointers_then_retries(tmp_path, line):
    state, live, tree, record, pointers = _fixture(tmp_path)
    source = INSTALLER.read_text(encoding="utf-8-sig")
    assert source.count(line) == 1
    injected = tmp_path / "injected-install.ps1"
    backup_copy = "$pendingBackup" in line
    fault = "        throw 'fixture publication failure'\n"
    if backup_copy:
        fault = ("                        [IO.File]::WriteAllBytes($pendingBackup, [byte[]](1, 2))\n"
                 "                        throw 'fixture partial backup failure'\n")
    injected.write_text(source.replace(line, fault + line), encoding="utf-8")

    failed = _run(injected, state)
    assert failed.returncode == 2, failed.stdout + failed.stderr
    assert (live / REPLACED).read_bytes() == OLD
    assert not (live / ADDED).exists()
    for name, content in pointers.items():
        assert (tree / name).read_bytes() == content
    assert not (record / "installed.json").exists()
    backup = record / "replaced" / REPLACED
    if backup_copy:
        assert list(backup.parent.iterdir()) == []
        assert "fixture partial backup failure" in failed.stdout
    else:
        assert backup.read_bytes() == OLD

    retried = _run(INSTALLER, state)
    assert retried.returncode == 0, retried.stdout + retried.stderr
    assert (live / REPLACED).read_bytes() == NEW
    assert (live / ADDED).read_bytes() == ADDED_BYTES
    assert not (tree / "next.json").exists()
    assert (tree / "current.json").read_bytes() == pointers["next.json"]
    assert (tree / "previous.json").read_bytes() == pointers["current.json"]
    assert (record / "replaced" / REPLACED).read_bytes() == OLD
    installed = json.loads((record / "installed.json").read_text(encoding="utf-8-sig"))
    assert installed["replaced"] == [REPLACED]
    assert installed["added"] == [ADDED]


def test_retry_refuses_to_overwrite_original_backup(tmp_path):
    state, live, tree, record, pointers = _fixture(tmp_path)
    backup = record / "replaced" / REPLACED
    backup.parent.mkdir()
    backup.write_bytes(OLD)
    (live / REPLACED).write_bytes(b"unrecognized live binary")

    result = _run(INSTALLER, state)
    assert result.returncode == 2, result.stdout + result.stderr
    assert backup.read_bytes() == OLD
    assert (live / REPLACED).read_bytes() == b"unrecognized live binary"
    for name, content in pointers.items():
        assert (tree / name).read_bytes() == content


@pytest.mark.parametrize("child_body, should_start", [
    ("exit 2", True),
    ("throw 'fixture restoration failure'", False),
])
def test_service_wrapper_starts_only_after_verified_restore(tmp_path, child_body, should_start):
    wrapper = APACHE.read_text(encoding="utf-8-sig")
    function = wrapper.split("function Install-Staged {", 1)[1].split("\nif ($Start)", 1)[0]
    (tmp_path / "Install-StagedNodus.ps1").write_text(child_body, encoding="utf-8")
    harness = tmp_path / "wrapper-check.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\nfunction Install-Staged {" + function
        + "\nInstall-Staged\nWrite-Output 'START WOULD RUN'\nexit 0\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        check=False,
    )
    assert ("START WOULD RUN" in result.stdout) is should_start, result.stdout + result.stderr
    assert (result.returncode == 0) is should_start, result.stdout + result.stderr
