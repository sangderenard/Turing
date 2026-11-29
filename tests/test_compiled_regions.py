"""The compiled-region marker: harmless at run time, one declaration in source."""
from __future__ import annotations

import pytest

from src.compiled_regions import (
    WHOLE_MODULE, CompiledRegion, compiled_region, is_region_marker, regions_in_source,
)


def test_marker_returns_the_function_unchanged_and_declares_it():
    def kernel(values):
        return sum(values)

    marked = compiled_region("test-kernel", "test.kernel.sum", kind="native-foundation")(kernel)
    assert marked is kernel and marked([1, 2, 3]) == 6
    region = kernel.__turing_compiled_region__
    assert region == CompiledRegion(
        "test-kernel", "test.kernel.sum", "native-foundation", "", "", "available",
        __name__, kernel.__qualname__)


SOURCE = '''
from src.compiled_regions import compiled_region, compiled_module

compiled_module(__name__, "whole", "test.whole", kind="blocking-first-unit")


@compiled_region("top", "test.top", consumes="ints", produces="an int")
def top(n):
    return n


class Owner:
    @classmethod
    @compiled_region("method", "test.method")
    def build(cls):
        return cls


def outer():
    @compiled_region("nested", "test.nested", disposition="rejected-hot-boundary")
    def inner():
        return 1
    return inner
'''


def test_source_reader_finds_every_marker_with_its_qualname():
    regions = regions_in_source(SOURCE, "pkg.module", "src/pkg/module.py")
    assert [(r.name, r.qualname) for r in regions] == [
        ("whole", WHOLE_MODULE), ("top", "top"), ("method", "Owner.build"),
        ("nested", "outer.<locals>.inner"),
    ]
    top = regions[1]
    assert (top.semantic, top.consumes, top.produces, top.source) == (
        "test.top", "ints", "an int", "src/pkg/module.py")
    assert regions[0].kind == "blocking-first-unit"
    assert regions[3].disposition == "rejected-hot-boundary"


def test_marker_arguments_must_be_literals():
    with pytest.raises(ValueError):
        regions_in_source("NAME = 'x'\n@compiled_region(NAME, 'y')\ndef f():\n    pass\n", "m")
    with pytest.raises(ValueError):
        regions_in_source("@compiled_region('x', 'y', colour='red')\ndef f():\n    pass\n", "m")


PROGRAM = '''
from src.compiled_regions import compiled_region

@compiled_region("probe-scale", "probe.scale")
def scale(x: float) -> float:
    return x * 2.0 + 1.0

def root(x: float) -> float:
    return scale(x) - 3.0
'''


def test_compiler_records_the_marker_and_does_not_lower_it():
    from pathlib import Path

    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

    contract = Path(__file__).resolve().parents[1] / "extraction_contracts" / "program_extraction.yaml"
    module, _outputs, _exports = lower_ast_source_to_ssa(
        PROGRAM, "root", name="marked_probe", extraction_contract=str(contract),
        progress=lambda _message: None,
    )
    book = module.metadata["identity_book"]
    page = dict.get(book.pages, "source_compiled_region")
    (row,) = page.rows()
    assert page.latest(row) == ("probe-scale", "probe.scale", "compiled-region", "", "",
                                "available")
    ref = book.latest_ref(book.registry.pages["source_compiled_region"], row)
    assert {source.page.name for source, _stage in book.edges_into(ref)} == {"source_span"}
    assert not any("compiled_region" in name for name in module.functions)


def test_pursued_definition_marker_is_read_from_its_modules_names():
    import ast

    from src.compiler.ast_control_normalization import _read_compiled_region_markers
    from src.compiler.identity_concordance import begin_identity_book, end_identity_book

    definition = ast.parse(
        "@mark('pursued', 'test.pursued', kind='native-foundation')\n"
        "def kernel(n):\n    return n\n").body[0]
    definition._turing_marker_names = {"mark": "compiled_region"}
    tree = ast.Module(body=[definition], type_ignores=[])
    _book, token = begin_identity_book()
    try:
        receipts = _read_compiled_region_markers(tree)
    finally:
        end_identity_book(token)
    assert [receipt["region"]["name"] for receipt in receipts] == ["pursued"]
    assert tree.body[0].decorator_list == []
    # An unstamped look-alike is the module's own code, left as it is.
    other = ast.parse("@mark('x', 'y')\ndef f():\n    pass\n")
    _book, token = begin_identity_book()
    try:
        assert _read_compiled_region_markers(other) == ()
    finally:
        end_identity_book(token)
    assert other.body[0].decorator_list


def test_is_region_marker_reads_the_decorator_node():
    import ast

    decorators = ast.parse(SOURCE).body[2].decorator_list  # def top
    assert is_region_marker(decorators[0])
    assert not is_region_marker(ast.parse("@classmethod\ndef f(): pass").body[0].decorator_list[0])
