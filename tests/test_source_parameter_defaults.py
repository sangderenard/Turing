"""Authored defaults are source facts used by planner formal bindings."""

import ast
import contextlib
import inspect
import io
from pathlib import Path
import textwrap
from types import SimpleNamespace

import pytest

from src.common.tensors.topological_reducer import reduce_abstract_tensor_topology
from src.common.tensors.abstraction import AbstractTensor
from src.compiler.concordance_declarations import (
    PLANNER_HIERARCHY, PLANNER_SPECIALIZATION_PAGE,
    PROVEN_LITERAL, SOURCE_PARAMETER_DEFAULT, SOURCE_SPAN,
    SpecializationFact, SpecializationSource,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import (
    CorrelationTable, Derived, Mode, begin_identity_book,
    end_identity_book,
)
from src.compiler.planner_concordance_posts import (
    _formal_identity_cells, _post_copy_planner_specializations,
    _post_planner_specialization,
)
from src.transmogrifier.graph.graph_express2 import ProcessGraph


@pytest.fixture
def source_book():
    book, token = begin_identity_book()
    try:
        yield book
    finally:
        end_identity_book(token)


def _reduced_function(source: str, name: str):
    graph = ProcessGraph(materialize_memory=False)
    with contextlib.redirect_stdout(io.StringIO()):
        graph.build_from_ast(ast.parse(source))
        reduce_abstract_tensor_topology(graph)
    return graph.function_table.entry(name).graph


def test_nested_contract_constant_specializes_the_shared_callee():
    sheets = Path(__file__).resolve().parents[1] / "extraction_contracts"
    policy = ExtractionContract(sheets / "program_extraction.yaml").with_program_abi({
        "records": {
            "Fluid": {"identity": "authored.Fluid", "fields": {"externally_scheduled": {
                "storage": "scalar", "dtype": "bool", "default": False, "constant": True,
            }}},
            "Engine": {"identity": "authored.Engine", "fields": {
                "fluid": {"storage": "record", "record": "Fluid"},
            }},
        },
        "bindings": [{"function": "root", "parameter": "engine", "record": "Engine"}],
        "values": [{"function": "root", "parameter": "a", "storage": "scalar",
                    "dtype": "int64", "python_type": "builtins.int"}],
    }).with_execution_file(sheets / "vehicle_full_native_execution.yaml")
    source = """
def select(a, external):
    if external:
        return a * 3
    return a + 1

def root(engine, a):
    return select(a, engine.fluid.externally_scheduled)
"""
    module, _outputs, _exports = lower_ast_source_to_ssa(
        source, "root", name="nested_contract_constant", extraction_contract=policy,
        progress=lambda _message: None, progress_bars=False,
    )
    book = module.metadata["identity_book"]
    page = book.page(PLANNER_SPECIALIZATION_PAGE)
    [shared] = [row for row in page.rows() if row[1] == "external" and "|fork" not in row[0][0]]
    assert page.latest(shared) == SpecializationFact(False, SpecializationSource.LITERAL)
    receipt = book.latest_ref(PLANNER_SPECIALIZATION_PAGE, shared)
    assert any(cell.page == PROVEN_LITERAL for cell, _stage in book.edges_into(receipt))


def test_positional_and_keyword_only_defaults_are_concorded(source_book):
    callee = _reduced_function(
        "def f(x, y=None, z=3, *, required, flag=False, absent=None):\n"
        "    return x\n",
        "f",
    )
    scope = tuple(callee.G.graph["authored_function_identity"])
    page = source_book.page(SOURCE_PARAMETER_DEFAULT)
    assert {row[1] for row in page.rows() if row[0] == scope} == {
        "y", "z", "flag", "absent",
    }
    for name, value in (("y", None), ("z", 3),
                        ("flag", False), ("absent", None)):
        ref = source_book.latest_ref(SOURCE_PARAMETER_DEFAULT, (scope, name))
        assert page.cell(ref.row, ref.column) == SpecializationFact(
            value, SpecializationSource.DEFAULT,
        )
        causes = tuple(source for source, _stage
                       in source_book.edges_into(ref))
        assert len(causes) == 3
        assert all(source.page == SOURCE_SPAN for source in causes)
        assert ref in _formal_identity_cells(callee, name)
    for name in ("x", "required"):
        assert source_book.latest_ref(
            SOURCE_PARAMETER_DEFAULT, (scope, name),
        ) is None
        assert not any(source.page == SOURCE_PARAMETER_DEFAULT
                       for source in _formal_identity_cells(callee, name))
    _post_copy_planner_specializations(
        callee, {"y": "stale graph default"}, {},
    )
    planned_row = (tuple(callee.G.graph["lexical_read_scope"]), "y")
    planned = source_book.latest_ref(PLANNER_SPECIALIZATION_PAGE, planned_row)
    assert source_book.page(PLANNER_SPECIALIZATION_PAGE).cell(
        planned.row, planned.column,
    ) == SpecializationFact(None, SpecializationSource.DEFAULT)
    authored = source_book.latest_ref(SOURCE_PARAMETER_DEFAULT, (scope, "y"))
    assert authored in {
        source for source, _stage in source_book.edges_into(planned)
    }
    module = SimpleNamespace(metadata={"identity_book": source_book})
    assert CorrelationTable._source_parameter_default_findings(module) == []


def test_planner_default_cites_authored_default_and_a_missing_cause_refuses(
    source_book,
):
    callee = _reduced_function(
        "def g(x, offset=4, *, enabled=False):\n"
        "    return x + offset\n",
        "g",
    )
    scope = tuple(callee.G.graph["authored_function_identity"])
    default = source_book.latest_ref(
        SOURCE_PARAMETER_DEFAULT, (scope, "offset"),
    )
    causes = _formal_identity_cells(callee, "offset")
    assert default in causes
    specialization = _post_planner_specialization(
        callee, "offset", SpecializationFact(4, SpecializationSource.DEFAULT),
        causes,
    )
    assert specialization is not None
    assert default in {
        source for source, _stage in source_book.edges_into(specialization)
    }

    source_spans = tuple(
        source for source, _stage in source_book.edges_into(default)
        if source.page == SOURCE_SPAN
    )
    source_book.post(
        SOURCE_PARAMETER_DEFAULT, (scope, "forged"),
        SpecializationFact(4, SpecializationSource.DEFAULT),
        stage=PLANNER_HIERARCHY,
        provenance=Derived(source_spans[:2]), mode=Mode.CONCORD,
    )
    module = SimpleNamespace(metadata={"identity_book": source_book})
    findings = CorrelationTable._source_parameter_default_findings(module)
    assert len(findings) == 1
    assert findings[0].kind == "source-parameter-default"


def test_lambda_defaults_keep_full_authored_scope(source_book):
    graph = ProcessGraph(materialize_memory=False)
    with contextlib.redirect_stdout(io.StringIO()):
        graph.build_from_ast(ast.parse(
            "choose = lambda x, y=None, *, flag=False: x\n"
        ))
        reduce_abstract_tensor_topology(graph)
    page = source_book.page(SOURCE_PARAMETER_DEFAULT)
    rows = tuple(page.rows())
    assert {row[1] for row in rows} == {"y", "flag"}
    assert all(len(row[0]) == 3 for row in rows)
    assert {row[1]: page.latest(row).value for row in rows} == {
        "y": None, "flag": False,
    }
    module = SimpleNamespace(metadata={"identity_book": source_book})
    assert CorrelationTable._source_parameter_default_findings(module) == []


def test_omitted_call_argument_uses_authored_default_in_full_pipeline():
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1]
        / "extraction_contracts/program_extraction.yaml"
    )
    module, _outputs, _exports = lower_ast_source_to_ssa(
        "def choose(x: int, offset=3):\n"
        "    return x + offset\n"
        "def root(x: int):\n"
        "    return choose(x)\n",
        "root", name="authored_default_call",
        extraction_contract=contract,
        progress=lambda _message: None, progress_bars=False,
    )
    book = module.metadata["identity_book"]
    rows = tuple(row for row in book.page(SOURCE_PARAMETER_DEFAULT).rows()
                 if row[1] == "offset" and row[0][1] == "choose")
    assert len(rows) == 1
    assert book.page(SOURCE_PARAMETER_DEFAULT).latest(rows[0]) == (
        SpecializationFact(3, SpecializationSource.DEFAULT)
    )
    assert CorrelationTable._source_parameter_default_findings(module) == []


def test_creation_zeros_authored_defaults_exist_at_source_ingestion(source_book):
    raw = inspect.unwrap(AbstractTensor.zeros)
    source = textwrap.dedent(inspect.getsource(raw))
    graph = ProcessGraph(materialize_memory=False)
    with contextlib.redirect_stdout(io.StringIO()):
        graph.build_from_ast(ast.parse(source))
    page = source_book.page(SOURCE_PARAMETER_DEFAULT)
    rows = tuple(row for row in page.rows() if row[0][1] == "zeros")
    assert {row[1] for row in rows} == {
        "dtype", "device", "cls", "requires_grad", "tape",
    }
    expected = {
        "dtype": None, "device": None, "cls": None,
        "requires_grad": False, "tape": None,
    }
    for row in rows:
        assert page.latest(row) == SpecializationFact(
            expected[row[1]], SpecializationSource.DEFAULT,
        )
    module = SimpleNamespace(metadata={"identity_book": source_book})
    assert CorrelationTable._source_parameter_default_findings(module) == []




def test_rewritten_body_revises_default_receipt_not_its_value(source_book):
    from src.transmogrifier.graph.graph_express2 import post_source_parameter_defaults
    tree = ast.parse("def f(x, *, result=None):\n    return x\n")
    graph = ProcessGraph(materialize_memory=False)
    with contextlib.redirect_stdout(io.StringIO()):
        graph.build_from_ast(tree)
    definition = tree.body[0]
    page = source_book.page(SOURCE_PARAMETER_DEFAULT)
    row = next(row for row in page.rows() if row[1] == "result")
    before = source_book.latest_ref(SOURCE_PARAMETER_DEFAULT, row)
    definition.body[0].value = ast.copy_location(ast.Constant(1), definition.body[0].value)
    post_source_parameter_defaults(definition)
    after = source_book.latest_ref(SOURCE_PARAMETER_DEFAULT, row)
    assert after != before
    assert page.cell(before.row, before.column) == page.cell(after.row, after.column)
    causes = tuple(c for c, _ in source_book.edges_into(after))
    assert before in causes
    assert len([c for c in causes if c.page == SOURCE_SPAN]) == 3
    module = SimpleNamespace(metadata={"identity_book": source_book})
    assert CorrelationTable._source_parameter_default_findings(module) == []
    post_source_parameter_defaults(definition)
    assert source_book.latest_ref(SOURCE_PARAMETER_DEFAULT, row) == after


def test_rewritten_default_value_still_refuses_disagreement(source_book):
    from src.transmogrifier.graph.graph_express2 import post_source_parameter_defaults
    tree = ast.parse("def f(x, *, result=None):\n    return x\n")
    graph = ProcessGraph(materialize_memory=False)
    with contextlib.redirect_stdout(io.StringIO()):
        graph.build_from_ast(tree)
    definition = tree.body[0]
    definition.args.kw_defaults[0] = ast.copy_location(
        ast.Constant(7), definition.args.kw_defaults[0])
    with pytest.raises(ValueError):
        post_source_parameter_defaults(definition)


def test_default_revision_rejects_a_different_source_occurrence(source_book, monkeypatch):
    import src.transmogrifier.graph.graph_express2 as ingestion
    tree = ast.parse("def f(x, *, result=None):\n    return x\n"
                     "def g(x, *, result=None):\n    return x\n")
    graph = ProcessGraph(materialize_memory=False)
    with contextlib.redirect_stdout(io.StringIO()):
        graph.build_from_ast(tree)
    f, g = tree.body
    original = ingestion.post_source_span
    foreign = original(g, g.args.kw_defaults[0])
    monkeypatch.setattr(ingestion, "post_source_span", lambda owner, node:
                        foreign if node is f.args.kw_defaults[0] else original(owner, node))
    with pytest.raises(ValueError, match="changed source occurrence"):
        ingestion.post_source_parameter_defaults(f)
