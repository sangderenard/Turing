from __future__ import annotations

import json


def _boundary(name, kind, source, semantic="compiler.region.test"):
    from src.compiler.whole_program_compiler_bootstrap import CompilerBoundary

    return CompilerBoundary(name, kind, source, "stage", semantic, "in", "out")


def test_region_is_built_once_and_rebuilt_only_when_its_source_changes(tmp_path, monkeypatch):
    from src.compiler import compiled_region_products as products
    from src.compiler import whole_program_compiler_bootstrap as bootstrap

    (tmp_path / "stage.py").write_text("def stage(value):\n    return value\n")
    regions = (
        _boundary("stage", "compiled-region", "stage.py"),
        _boundary("graph", "native-foundation", "stage.py",
                  semantic="compiler.graph.dependency_levels"),
        _boundary("outer", "outer-partition", "stage.py"),
        _boundary("copy", "rejected-boundary", "stage.py"),
    )
    builds, published = [], []
    monkeypatch.setattr(products, "REPOSITORY", tmp_path)
    monkeypatch.setattr(products, "PRODUCTS", tmp_path / "build")
    monkeypatch.setattr(bootstrap, "collected_boundaries", lambda: regions)

    def build(boundary, root, progress, jobs):
        builds.append(root.name)
        (root / "product").mkdir(parents=True, exist_ok=True)
        return "verified 1 native probe(s)"

    monkeypatch.setattr(products, "_build_project_region", build)
    installs = []
    monkeypatch.setattr(products, "_install_foundation",
                        lambda boundary, progress: installs.append(boundary.semantic)
                        or (("built", "", "") if len(installs) == 1 else ("current", "", "")))
    monkeypatch.setattr(products, "_publish_project_regions",
                        lambda: published.append(sorted(
                            p.parent.name for p in (tmp_path / "build").glob("*/*/region.json"))))

    first = {status.name: status.status for status in products.build_compiled_regions()}
    second = {status.name: status.status for status in products.build_compiled_regions()}
    (tmp_path / "stage.py").write_text("def stage(value):\n    return value + 1\n")
    third = {status.name: status.status for status in products.build_compiled_regions()}

    assert second["graph"] == "current" and len(installs) == 3
    assert first == {"stage": "built", "graph": "built",
                     "outer": "scheduled-elsewhere", "copy": "rejected"}
    assert second["stage"] == "current"
    assert third["stage"] == "built"
    assert len(builds) == 2 and builds[0] != builds[1]
    versions = list((tmp_path / "build" / "stage").iterdir())
    assert [path.name for path in versions] == [builds[1]]  # the stale version is pruned
    receipt = json.loads((versions[0] / "region.json").read_text())
    assert receipt["status"] == "built" and receipt["version"] == builds[1]


def test_refused_region_keeps_its_receipt_and_is_not_retried_until_source_changes(
    tmp_path, monkeypatch,
):
    from src.compiler import compiled_region_products as products
    from src.compiler import whole_program_compiler_bootstrap as bootstrap

    (tmp_path / "stage.py").write_text("def stage(value):\n    return value\n")
    monkeypatch.setattr(products, "REPOSITORY", tmp_path)
    monkeypatch.setattr(products, "PRODUCTS", tmp_path / "build")
    monkeypatch.setattr(bootstrap, "collected_boundaries",
                        lambda: (_boundary("stage", "compiled-region", "stage.py"),))
    monkeypatch.setattr(products, "_publish_project_regions", lambda: None)

    def refuse(boundary, root, progress, jobs):
        raise ValueError("stage did not verify")

    monkeypatch.setattr(products, "_build_project_region", refuse)
    (status,) = products.build_compiled_regions()
    assert "did not verify" in json.loads(
        (tmp_path / "build" / "stage" / status.version / "region.json").read_text())["detail"]
    monkeypatch.setattr(products, "_build_project_region",
                        lambda *a: (_ for _ in ()).throw(AssertionError("retried")))
    (again,) = products.build_compiled_regions()
    calls = []
    monkeypatch.setattr(products, "_build_project_region",
                        lambda *a: calls.append(1) or "verified")
    (retried,) = products.build_compiled_regions(retry_refused=True)

    assert status.status == "refused" and again.status == "refused"
    assert retried.status == "built" and calls == [1]
