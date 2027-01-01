"""A selected factory remains the source of both entry and cleanup."""

from pathlib import Path

from src.compiler.concordance_declarations import (
    SOURCE_DEFINITION, SOURCE_EXCEPTION_INGESTION, SOURCE_RESOURCE_CONVERSION,
    SOURCE_SPAN,
)
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa


CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"


def test_selected_context_uses_the_pursued_generator_and_protects_one_body():
    source = """\
from contextlib import nullcontext as passthrough
from src.common.tensors.autograd import autograd as recording
def root(enabled: bool):
    manager = passthrough() if enabled else recording.no_grad()
    with manager:
        enabled = False
        result = 7
    return result
"""
    graphs = []
    lower_ast_source_to_ssa(
        source, "root", extraction_contract=CONTRACT,
        stop_after_compilation_unit_plan=True, resolved_process_graph_sink=graphs.append,
        progress=lambda _: None, progress_bars=False,
    )
    parent, = graphs
    book = parent.G.graph["compilation_unit_identity_book"]
    conversions = book.page(SOURCE_RESOURCE_CONVERSION)
    row, = (row for row in conversions.rows() if row[0].row[1] == "root")
    source, ordinal = row
    assert ordinal == 0
    assert book.page(SOURCE_SPAN).cell(source.row, source.column).kind == "With"
    _, (on, off), (on_exit, off_exit) = conversions.latest(row)
    assert len(on) == 1 and not on_exit
    assert off[1] == book.latest_ref(
        SOURCE_DEFINITION, ("src.common.tensors.autograd", "Autograd.no_grad"),
    )
    assert len(off_exit) == 1
    assert book.page(SOURCE_SPAN).cell(off_exit[0].row, off_exit[0].column).kind == "AugAssign"
    exceptions = book.page(SOURCE_EXCEPTION_INGESTION)
    converted, = (row for row in exceptions.rows() if row[0].row[1] == "root")
    before, _, _ = exceptions.latest(converted)
    assert before.count("id='result', ctx=Store()") == 1
    assert before.count("attr='_no_grad_depth'") == 2
    assert "op=Add()" in before and "op=Sub()" in before
    assert "finalbody=[If(" in before
