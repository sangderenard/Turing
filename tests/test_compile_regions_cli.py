import pytest

from src.compiler import compiled_region_products
from tools import compile_regions


@pytest.mark.parametrize("arguments", [
    ["octet-lz-encode", "unknown"],
    ["--list", "unknown"],
])
def test_unknown_region_refuses_before_build(arguments, monkeypatch, capsys):
    def unexpected_build(*args, **kwargs):
        pytest.fail("unknown name reached build_compiled_regions")

    monkeypatch.setattr(compiled_region_products, "build_compiled_regions", unexpected_build)
    with pytest.raises(SystemExit) as error:
        compile_regions.main(arguments)

    assert error.value.code == 2
    assert "unknown region(s): unknown; see --list" in capsys.readouterr().err


@pytest.mark.parametrize(("arguments", "expected"), [([], None), (["--jobs", "1"], 1)])
def test_named_region_forwards_worker_limit(arguments, expected, tmp_path, monkeypatch):
    from src.compiler import project_compilation_product as project

    calls = []

    def capture_product(source, directory, *, entries, jobs, **kwargs):
        calls.append((entries, jobs))
        return {"automatic_native_verification": [{
            "qualified_name": entries[0], "status": "verified", "probe_count": 3,
            "native_probe_count": 3, "fallback_probe_count": 0,
        }]}

    monkeypatch.setattr(compiled_region_products, "PRODUCTS", tmp_path)
    monkeypatch.setattr(compiled_region_products, "_publish_project_regions", lambda: None)
    monkeypatch.setattr(project, "compile_project_product", capture_product)
    monkeypatch.setattr(project, "verify_project_units_automatically",
                        lambda _: pytest.fail("region repeated the product's verification"))

    assert compile_regions.main([*arguments, "octet-lz-encode"]) == 0
    assert calls == [(("lz_encode",), expected)]


@pytest.mark.parametrize("change", [
    {"qualified_name": "another_unit"},
    {"native_probe_count": 0, "probe_count": 0},
    {"native_probe_count": 1, "fallback_probe_count": 2},
    {"native_probe_count": 2},
    {"status": "failed"},
])
def test_named_region_requires_all_probes_on_native_entry(change, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src.compiler import project_compilation_product as project

    receipt = {"qualified_name": "lz_encode", "status": "verified",
               "native_probe_count": 3, "probe_count": 3, "fallback_probe_count": 0}
    receipt.update(change)
    monkeypatch.setattr(project, "compile_project_product",
                        lambda *args, **kwargs: {"automatic_native_verification": [receipt]})
    boundary = SimpleNamespace(source="source.py", entrypoint="lz_encode")
    with pytest.raises(ValueError, match="lz_encode did not verify"):
        compiled_region_products._build_project_region(boundary, tmp_path, None, 1)


def test_nonpositive_jobs_refused_without_a_region_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(compiled_region_products, "PRODUCTS", tmp_path)
    with pytest.raises(SystemExit) as error:
        compile_regions.main(["--jobs", "0", "octet-lz-encode"])
    assert error.value.code == 2
    with pytest.raises(ValueError, match="jobs must be positive"):
        compiled_region_products.build_compiled_regions(["octet-lz-encode"], jobs=0)
    assert not list(tmp_path.iterdir())
