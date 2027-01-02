"""A class scope retains construction, guarded entry and non-suppressing cleanup."""

import pytest

from src.compiler.concordance_declarations import (
    SOURCE_DEFINITION, SOURCE_EXCEPTION_INGESTION, SOURCE_RESOURCE_CONVERSION,
)
from src.compiler.exception_graph import MissingResourceControlTopology
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa


class _Suppresses:
    def __enter__(self):
        return None

    def __exit__(self, kind, error, trace):
        return True


class _Observes:
    def __enter__(self):
        return None

    def __exit__(self, kind, error, trace):
        self.observed = error


def _lower(source, bindings=None):
    graphs = []
    contract = ExtractionContract("extraction_contracts/program_extraction.yaml").with_sources(
        [(__name__, __file__)]
    )
    lower_ast_source_to_ssa(
        source, "root", name="class_context", python_bindings=bindings or {},
        extraction_contract=contract, progress=lambda _: None, progress_bars=False,
        identity_log_level="summary", stop_after_compilation_unit_plan=True,
        resolved_process_graph_sink=graphs.append,
    )
    graph, = graphs
    return graph.G.graph["compilation_unit_identity_book"]


def test_pursued_class_keeps_one_receiver_and_guarded_exit():
    book = _lower("""
from src.common.tensors.abstraction_methods.creation import _CreationTapeCtx as Scope
def root(n: int):
    with Scope(requires_grad=False, tape=None):
        result = n + 1
    return result
""")
    conversions = book.page(SOURCE_RESOURCE_CONVERSION)
    row, = (row for row in conversions.rows() if row[0].row[1] == "root")
    _, (entries,), (exits,) = conversions.latest(row)
    module = "src.common.tensors.abstraction_methods.creation"
    assert book.latest_ref(SOURCE_DEFINITION, (module, "_CreationTapeCtx.__enter__")) in entries
    assert book.latest_ref(SOURCE_DEFINITION, (module, "_CreationTapeCtx.__exit__")) in exits
    exceptions = book.page(SOURCE_EXCEPTION_INGESTION)
    source, = (row for row in exceptions.rows() if row[0].row[1] == "root")
    before, _, _ = exceptions.latest(source)
    assert before.count("id='Scope', ctx=Load()") == 1
    assert before.count("id='result', ctx=Store()") == 1
    assert before.count("attr='tape', ctx=Store()") == 2
    assert before.index("id='Scope'") < before.index("Try(") < before.index("id='result'")
    assert before.index("id='result'") < before.index("finalbody=")


@pytest.mark.parametrize("manager", [_Suppresses, _Observes])
def test_exception_sensitive_exit_keeps_its_resource_demand(manager):
    with pytest.raises(MissingResourceControlTopology):
        _lower("""
def root(n: int):
    with Scope():
        result = n + 1
    return result
""", {"Scope": manager})
