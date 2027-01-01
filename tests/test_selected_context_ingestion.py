"""A selected factory remains the source of both entry and cleanup."""

import ast
from pathlib import Path

import pytest

from src.compiler.concordance_declarations import (
    SOURCE_DEFINITION, SOURCE_EXCEPTION_INGESTION, SOURCE_RESOURCE_CONVERSION,
    SOURCE_SPAN,
)
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import current_identity_book
from src.transmogrifier.graph import graph_express2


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


def test_watched_instance_inside_grad_keeps_the_context_generator(monkeypatch):
    """Inspect the actual pursued method, before unrelated later lowering."""
    owner = ("src.common.tensors.autograd", "Autograd.grad")
    manager = (owner[0], "Autograd.no_grad")
    expand = graph_express2._expand_unresolved_ast_parents

    class ObservedPursuit(Exception):
        pass

    def observe(*args, **kwargs):
        result = expand(*args, **kwargs)
        book = current_identity_book()
        if book.latest_ref(SOURCE_DEFINITION, owner) is None:
            return result
        definition, = (
            node for node in ast.walk(result[0])
            if isinstance(node, ast.FunctionDef)
            and getattr(node, "_python_source_identity", None) == owner
        )
        generator = book.latest_ref(SOURCE_DEFINITION, manager)
        assert generator is not None
        conversions = book.page(SOURCE_RESOURCE_CONVERSION)
        converted = [row for row in conversions.rows() if row[0].row[:2] == owner]
        assert len(converted) == 1
        row, = converted
        _, (_, disabled), (_, cleanup) = conversions.latest(row)
        assert generator in disabled and len(cleanup) == 1
        receipt = book.latest_ref(SOURCE_RESOURCE_CONVERSION, row)
        protected, = (
            node for node in ast.walk(definition) if isinstance(node, ast.Try)
            and getattr(node, "_turing_resource_conversion", None) == receipt
        )
        assert isinstance(protected.finalbody[0], ast.If)
        assert any(isinstance(node, ast.For) for node in protected.body)
        raise ObservedPursuit

    monkeypatch.setattr(graph_express2, "_expand_unresolved_ast_parents", observe)
    with pytest.raises(ObservedPursuit):
        lower_ast_source_to_ssa(
            "from src.common.tensors import AbstractTensor\n"
            "def root(output, inputs, enabled: bool):\n"
            "    return AbstractTensor.autograd.grad(output, inputs, record_backward=enabled)\n",
            "root", extraction_contract=CONTRACT, stop_after_compilation_unit_plan=True,
            progress=lambda _: None, progress_bars=False,
        )


def test_receiver_alternatives_must_all_bind_the_same_method_descriptor():
    from src.common.tensors.autograd import Autograd, autograd

    class Override(Autograd):
        no_grad = Autograd.forward_observation

    target = Autograd.no_grad
    receiver = graph_express2._merge_ast_reference(Autograd, autograd)
    assert graph_express2._receiver_binds_method(receiver, "no_grad", target)
    differing = graph_express2._merge_ast_reference(receiver, Override)
    assert not graph_express2._receiver_binds_method(differing, "no_grad", target)
    missing = graph_express2._merge_ast_reference(receiver, object)
    assert not graph_express2._receiver_binds_method(missing, "no_grad", target)
