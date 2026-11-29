"""The public compiler product uses retained bytes and the ordinary authored-page inventory."""
import hashlib
import http.client
import json
from urllib.parse import quote

import pytest

from src.compiler.application_product import ApplicationProduct, ExecutionProduct, ProductFile, TargetProduct
from tools.compiler_release_files import collect

from meowdoku import authored_pages, page_abi, register_site_bundle, workspace_accounting
from tests.test_meowdoku_access import _get, _member, tiered
from tools.publish_compiler_product import SAMPLE, publish


def test_prepared_compiler_product_matches_the_retained_law(tmp_path):
    bundle = publish(tmp_path)
    _, _, files, manifest = authored_pages._bundle_inventory(bundle.directory)
    assert page_abi.from_manifest(manifest, files)["access"]["required_capabilities"] == []
    assert manifest["compiler"]["backend"] == "prebuilt-program-interior"
    assert (bundle.directory / SAMPLE.name).read_bytes() == SAMPLE.read_bytes()
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    assert sample["abi"]["outputs"] == ["r"] and sample["abi"]["count"] == 1024
    assert set(files) == {"index.html", "compiler.js", "mathlab_wgsl_timing.js", SAMPLE.name, "source/compiler.js", "product-frame-client.js"}


def test_selected_outputs_follow_application_digests_and_explicit_files(tmp_path):
    api = tmp_path / "program.abi.json"
    api.write_bytes(b"{}")
    library = tmp_path / "product.so"
    library.write_bytes(b"selected runtime")
    reduction = tmp_path / "selected + reduction.py"
    reduction.write_bytes(b"# prepared reduction")
    (tmp_path / "private.py").write_bytes(b"omitted")
    application = ApplicationProduct("fixture", ProductFile.from_root(tmp_path, api.name), "main",
        targets={"native": TargetProduct(execution=ExecutionProduct("native-library", ProductFile.from_root(tmp_path, library.name)))})
    manifest = application.write(tmp_path / "application.json")
    files, entries = collect(manifest, [reduction])
    assert set(files) == {"application/application.json", "application/product.so", "application/program.abi.json",
                          "numpy/selected + reduction.py"}
    assert {item["path"] for item in entries} == set(files)
    with pytest.raises(ValueError, match="duplicate"):
        collect(reductions=[reduction, reduction])
    library.write_bytes(b"changed since production")
    with pytest.raises(ValueError, match="differs from its application manifest"):
        collect(manifest)


def test_anonymous_download_of_explicitly_baked_file(tiered, tmp_path, monkeypatch, capsys):
    port, set_tier, sessions = tiered
    set_tier("dev")
    _member(sessions, "compiler_author")
    owner = sessions.accounts.ensure_user("compiler_author", "correcthorse1")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = workspace_accounting.Store(sessions.accounts_db, workspace, capacity_bytes=1_000_000,
                                       user_quota_bytes=1_000_000, free_floor_bytes=0)
    wid = store.reserve(owner, 100_000, base_revision="b" * 64)
    reduction = tmp_path / "chosen + reduction.py"
    reduction.write_bytes(b"# saved output")
    bundle = publish(workspace / wid, reductions=[reduction])
    register_site_bundle.main(["--accounts-db", str(sessions.accounts_db), "--workspace-id", wid,
                               "--bundle-dir", str(bundle.directory)])
    draft = json.loads(capsys.readouterr().out)["id"]
    monkeypatch.setenv("SPEAKTOME_PRODUCT_ORIGIN", "https://products.example")
    assert _get(port, f"/p/{draft}/?view=files")[0] == 404
    with authored_pages.connect(sessions.accounts_db) as db:
        release = authored_pages.bake(db, owner, draft)["id"]
    status, index = _get(port, f"/p/{release}/?view=files")
    path = f"/p/{release}/numpy/{quote(reduction.name)}?download=1"
    assert status == 200 and "https://products.example" + path in index
    assert hashlib.sha256(reduction.read_bytes()).hexdigest() in index
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path, headers={"Host": "products.example"})
        response = conn.getresponse()
        assert response.status == 200 and response.read() == reduction.read_bytes()
        assert response.getheader("Content-Disposition") == "attachment; filename*=UTF-8\x27\x27" + quote(reduction.name)
    finally:
        conn.close()

