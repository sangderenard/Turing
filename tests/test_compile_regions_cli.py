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
