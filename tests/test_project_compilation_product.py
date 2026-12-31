from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import pickle
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.compile_project_catalogue as compile_project_catalogue
from src.compiler.glsl_deployment_strategy import (
    CompilationSubdivisionRequired,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.precompile_to_ssa import (
    SSALoweringIncompleteError,
    SSALoweringShortfall,
)

from src.compiler.project_compilation_product import (
    _accepted_physical_output_paths,
    _authored_module_record_contracts,
    adaptive_worker_memory_ceiling,
    compilation_creep_frontier,
    compile_project_call,
    compile_project_bootstrap_creep,
    compile_project_product,
    compile_process_graph_creep,
    compile_process_graph_subdivision_plan,
    compile_resolved_process_graph_unit,
    compiler_toolchain_fingerprint,
    authored_control_contract,
    authored_closure_contract,
    authored_definition_sha256,
    authored_parameter_contract,
    authored_return_contract,
    detach_repository_ssa_frontend,
    discover_authored_calls,
    dependency_ordered_records,
    dependency_ordered_authored_calls,
    encoded_call_name,
    native_unit_name,
    partition_authored_source,
    open_project_compilation_product,
    publish_process_graph_subdivision_plan,
    process_graph_plan_parallel_width,
    project_process_graph_acceptance,
    ready_process_graph_unit_indices,
    resident_bytes,
    source_region_integral_accounting,
    verify_structural_resident_table_integral,
    verify_project_scalar_units_automatically,
)


def test_authored_module_record_contracts_carry_aggregate_field_producers(
    tmp_path, monkeypatch,
):
    package = tmp_path / "producer_contracts"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    source = package / "model.py"
    source.write_text(
        """
class Model:
    def __init__(self):
        self.current = None

    def publish(self):
        snapshot = {"count": 1, "payload": object()}
        self.current = snapshot

    def read(self):
        return tuple(self.current.items())
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    module_name, contracts = _authored_module_record_contracts(source)

    assert module_name == "producer_contracts.model"
    assert contracts == {("Model", "current"): "dict"}


@pytest.fixture
def _fresh_compile_book():
    # One compile book per test, as the real pipeline opens one per compile.
    from src.compiler.identity_concordance import begin_identity_book, end_identity_book

    _book, token = begin_identity_book()
    try:
        yield
    finally:
        end_identity_book(token)


def _returning_function(name, *value_ids, bool_ids=()):
    """A named Function returning ``value_ids``, with its ssa_value rows posted.

    Stands in for precompile_to_ssa's authored-SSA publication.
    """

    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue
    from tests.compiler_provenance_inputs import publish_authored_ssa

    values = [SSAValue(value_id, "bool" if value_id in bool_ids else "int64")
        for value_id in value_ids]
    function = Function(name, [], {"entry": BasicBlock("entry", [
        Instr("Ret", values, None),
    ])})
    book = publish_authored_ssa({name: function})
    return function, book


@pytest.mark.usefixtures("_fresh_compile_book")
def test_record_return_layout_expands_the_conceptual_output_path():
    from src.compiler.concordance_declarations import RECORD_RETURN_LAYOUT_STAGE
    from src.compiler.ssa_record_return_state import post_record_return_layout

    function, _book = _returning_function("record_return", 12, 11, 6, 8)
    # Stands in for fortran_c_shell's record-ABI post of RECORD_RETURN_LAYOUT.
    post_record_return_layout(
        function, None, 12, (11, 6, 8), stage=RECORD_RETURN_LAYOUT_STAGE,
    )

    paths, kind = _accepted_physical_output_paths(
        {(0,): 12}, {6, 8, 11}, function, None,
    )

    assert paths == {(0,): 11, (1,): 6, (2,): 8}
    assert kind == "tuple"


@pytest.mark.usefixtures("_fresh_compile_book")
def test_record_return_layout_does_not_mask_a_published_disagreement():
    from src.compiler.concordance_declarations import RECORD_RETURN_LAYOUT_STAGE
    from src.compiler.ssa_record_return_state import post_record_return_layout

    function, _book = _returning_function("record_return", 12, 11, 6, 8, 13)
    # Stands in for fortran_c_shell's record-ABI post of RECORD_RETURN_LAYOUT.
    post_record_return_layout(
        function, None, 12, (11, 6, 8), stage=RECORD_RETURN_LAYOUT_STAGE,
    )

    paths, kind = _accepted_physical_output_paths(
        {(0,): 12}, {6, 8, 13}, function, None,
    )

    assert paths == {(0,): 12}
    assert kind is None


@pytest.mark.usefixtures("_fresh_compile_book")
def test_native_output_path_reads_the_concorded_return_identity():
    from src.compiler.fortran_c_shell import _publish_concorded_output_identities

    function, book = _returning_function("read_header_return", 4, 13, 43)
    _publish_concorded_output_identities(function, {13: 43})
    assert function.metadata.get("value_aliases", {}) == {}
    paths, kind = _accepted_physical_output_paths(
        {(0,): 4, (1,): 13}, {4, 43}, function, "tuple", book=book,
    )
    assert paths == {(0,): 4, (1,): 43}
    assert kind == "tuple"


@pytest.mark.usefixtures("_fresh_compile_book")
def test_native_output_path_rejects_a_forged_return_identity_snapshot():
    from src.compiler.fortran_c_shell import _publish_concorded_output_identities

    function, book = _returning_function("read_header_return", 4, 13, 43)
    _publish_concorded_output_identities(function, {13: 43})
    function.metadata["output_identity_aliases"] = ((13, 4),)
    with pytest.raises(ValueError, match="output identity concordance disagreement"):
        _accepted_physical_output_paths(
            {(0,): 4, (1,): 13}, {4, 43}, function, "tuple", book=book,
        )


@pytest.mark.usefixtures("_fresh_compile_book")
def test_optional_tuple_return_layout_expands_all_physical_leaf_receipts():
    from src.compiler.concordance_declarations import (
        OPTIONAL_VALUE_STRUCTURE, STRUCTURAL_CONCORDANCE,
    )
    from src.compiler.identity_concordance import Derived, Mode
    from src.compiler.ssa_record_return_state import (
        function_scope_of, identity_cells,
    )
    from src.compiler.structural_concordance import publish_aggregate_return_layout

    function, book = _returning_function(
        "optional_tuple", 21, 22, 31, 32, bool_ids=(22, 32),
    )
    # Stands in for ssa_optional_values' OPTIONAL_VALUE_STRUCTURE and
    # AGGREGATE_RETURN_LAYOUT posts, one per (payload, presence) pair.
    for payload, presence in ((21, 22), (31, 32)):
        cell = book.post(
            OPTIONAL_VALUE_STRUCTURE, (function_scope_of(function), payload),
            (payload, presence), stage=STRUCTURAL_CONCORDANCE,
            provenance=Derived(identity_cells(function, payload, presence)),
            mode=Mode.CONCORD,
        )
        publish_aggregate_return_layout(
            function, payload, (payload, presence), sources=(cell,),
            stage=STRUCTURAL_CONCORDANCE, book=book,
        )

    paths, kind = _accepted_physical_output_paths(
        {}, {21, 22, 31, 32}, function, None, book=book,
    )

    assert paths == {
        (0, 0): 21,
        (0, 1): 22,
        (1, 0): 31,
        (1, 1): 32,
    }
    assert kind == "tuple"

def test_source_acceptance_does_not_import_linked_repository_ssa_cells():
    import networkx as nx

    from src.compiler.concordance_declarations import (
        INGESTION,
        INGESTION_VALUE,
        INGEST_SOURCE,
        NodeFact,
    )
    from src.compiler.identity_concordance import (
        IdentityBook,
        Mode,
        Novel,
        Ref,
    )
    from src.transmogrifier.ssa import IRModule

    book = IdentityBook()
    local = book.post(
        INGESTION_VALUE,
        (("ingestion:caller", 0), 1),
        NodeFact("Name", "input", "value"),
        stage=INGESTION,
        provenance=Novel(INGEST_SOURCE, ()),
        mode=Mode.CONCORD,
    )
    linked_module = IRModule(functions={})
    linked_module.metadata["foreign_return_site"] = Ref(
        INGESTION_VALUE,
        (("ingestion:linked-worker", 0), 2),
        0,
    )
    definition = ast.parse("def linked(value):\n    return value\n").body[0]
    definition._linked_repository_ssa_module = linked_module
    body_graph = nx.DiGraph()
    body_graph.add_node(1, source_cell=local, expr_obj=definition)
    body = SimpleNamespace(G=body_graph)
    table = SimpleNamespace(entry=lambda _reference: SimpleNamespace(
        graph=body,
        qualified_name="linked",
    ))
    graph = SimpleNamespace(function_table=table, G=SimpleNamespace(graph={}))

    projected = project_process_graph_acceptance(graph, (0,), book=book)

    assert projected.page(INGESTION_VALUE.name).cell(local.row, 0) == book.page(
        INGESTION_VALUE.name
    ).cell(local.row, 0)
    assert projected.page(INGESTION_VALUE.name).latest(
        (("ingestion:linked-worker", 0), 2)
    ) is None


def test_source_acceptance_projects_concorded_value_classes():
    import networkx as nx

    from src.compiler.concordance_declarations import (
        INGESTION,
        INGESTION_VALUE,
        INGEST_SOURCE,
        REDUCTION,
        SOURCE_VALUE_CLASS,
        NodeFact,
    )
    from src.compiler.identity_concordance import (
        Derived,
        IdentityBook,
        Mode,
        Novel,
    )

    scope = ("compiler_probe", "RowField.admits")
    ingestion_scope = ("ingestion:row-field", 0)
    book = IdentityBook()
    source = book.post(
        INGESTION_VALUE,
        (ingestion_scope, 1),
        NodeFact("Name", "input", "self"),
        stage=INGESTION,
        provenance=Novel(INGEST_SOURCE, ()),
        mode=Mode.CONCORD,
    )
    value_class = book.post(
        SOURCE_VALUE_CLASS,
        (scope, 1),
        ("RowField", 1, "method receiver"),
        stage=REDUCTION,
        provenance=Derived((source,)),
        mode=Mode.CONCORD,
    )
    body_graph = nx.DiGraph()
    body_graph.graph.update({
        "authored_function_identity": scope,
        "function_name": "admits",
    })
    body_graph.add_node(
        1,
        type="Input",
        value_id=1,
        source_cell=source,
        attributes={"binding_name": "self", "binding_kind": "parameter"},
    )
    body = SimpleNamespace(G=body_graph)
    table = SimpleNamespace(entry=lambda _reference: SimpleNamespace(
        graph=body,
        qualified_name="RowField.admits",
    ))
    graph = SimpleNamespace(function_table=table, G=SimpleNamespace(graph={}))

    projected = project_process_graph_acceptance(graph, (0,), book=book)

    assert projected.page(SOURCE_VALUE_CLASS.name).latest(
        (scope, 1)
    ) == book.page(SOURCE_VALUE_CLASS.name).latest((scope, 1))
    assert projected.stamp_of(value_class) == book.stamp_of(value_class)


def test_source_acceptance_projects_exact_parameter_annotation_declaration():
    import networkx as nx

    from src.compiler.concordance_declarations import (
        CLASS_DECLARATION,
        INGESTION,
        INGEST_SOURCE,
        PARAMETER_ANNOTATION,
        ClassFact,
    )
    from src.compiler.identity_concordance import (
        Derived,
        IdentityBook,
        Mode,
        Novel,
    )

    identity = ("compiler_probe", "IdentityBook.__init__")
    book = IdentityBook()
    class_cell = book.post(
        CLASS_DECLARATION,
        ("compiler_probe", "Registry"),
        ClassFact("Registry", ()),
        stage=INGESTION,
        provenance=Novel(INGEST_SOURCE, ()),
        mode=Mode.CONCORD,
    )
    annotation_row = (*identity, "registry")
    annotation_cell = book.post(
        PARAMETER_ANNOTATION,
        annotation_row,
        "Registry | None",
        stage=INGESTION,
        provenance=Derived((class_cell,)),
        mode=Mode.CONCORD,
    )
    body_graph = nx.DiGraph()
    body_graph.graph.update({
        "authored_function_identity": identity,
        "function_name": "IdentityBook.__init__",
        "function_parameters": ("registry",),
    })
    body = SimpleNamespace(G=body_graph)
    table = SimpleNamespace(entry=lambda _reference: SimpleNamespace(
        graph=body,
        qualified_name="compiler_probe.IdentityBook.__init__",
    ))
    graph = SimpleNamespace(function_table=table, G=SimpleNamespace(graph={}))

    projected = project_process_graph_acceptance(graph, (0,), book=book)

    assert projected.latest_ref(
        PARAMETER_ANNOTATION, annotation_row,
    ) == annotation_cell
    assert projected.latest_ref(
        CLASS_DECLARATION, ("compiler_probe", "Registry"),
    ) == class_cell


def test_source_acceptance_projects_sort_contract_named_by_graph_view():
    import networkx as nx

    from src.compiler.concordance_declarations import (
        INGESTION,
        INGESTION_VALUE,
        INGEST_SOURCE,
        REDUCTION,
        SOURCE_SORT_CONTRACT,
        NodeFact,
        SourceSortContract,
    )
    from src.compiler.identity_concordance import (
        Derived,
        IdentityBook,
        Mode,
        Novel,
    )

    scope = ("compiler_probe", "sort_rows")
    ingestion_scope = ("ingestion:sort-rows", 0)
    book = IdentityBook()
    source = book.post(
        INGESTION_VALUE,
        (ingestion_scope, 1),
        NodeFact("Call", "sort", "rows.sort"),
        stage=INGESTION,
        provenance=Novel(INGEST_SOURCE, ()),
        mode=Mode.CONCORD,
    )
    row = (scope, 1)
    contract = SourceSortContract(
        "sort_key_mapping_getitem", (2,), 0, False, 3,
    )
    cell = book.post(
        SOURCE_SORT_CONTRACT, row, contract,
        stage=REDUCTION, provenance=Derived((source,)),
        mode=Mode.CONCORD,
    )
    body_graph = nx.DiGraph()
    body_graph.graph.update({
        "authored_function_identity": scope,
        "function_name": "sort_rows",
    })
    body_graph.add_node(
        1, type="Call", value_id=1, source_cell=source,
        attributes={"source_sort_contract_row": row},
    )
    body = SimpleNamespace(G=body_graph)
    table = SimpleNamespace(entry=lambda _reference: SimpleNamespace(
        graph=body, qualified_name="compiler_probe.sort_rows",
    ))
    graph = SimpleNamespace(function_table=table, G=SimpleNamespace(graph={}))

    projected = project_process_graph_acceptance(graph, (0,), book=book)

    assert projected.page(SOURCE_SORT_CONTRACT.name).latest(row) == contract
    assert projected.stamp_of(cell) == book.stamp_of(cell)


def _record_declaration_book():
    """A book holding one declared record ``Page`` with an optional field
    ``book``: the ``class_declaration``, ``class_field_declaration`` and
    ``source_record_view_schema`` cells ingestion posts, and the ProgramABI
    receipt that names the schema row."""
    from src.compiler.concordance_declarations import (
        CLASS_DECLARATION,
        CLASS_FIELD_DECLARATION,
        INGESTION,
        INGEST_SOURCE,
        SOURCE_RECORD_VIEW_SCHEMA,
        ClassFact,
        FieldFact,
    )
    from src.compiler.identity_concordance import (
        Derived,
        IdentityBook,
        Mode,
        Novel,
    )

    book = IdentityBook()
    schema_row = ("compiler_probe", "Page")
    class_cell = book.post(
        CLASS_DECLARATION, schema_row, ClassFact("Page", ()),
        stage=INGESTION, provenance=Novel(INGEST_SOURCE, ()),
        mode=Mode.CONCORD,
    )
    field_cell = book.post(
        CLASS_FIELD_DECLARATION, (*schema_row, "book"),
        FieldFact("record", "Book | None", ()),
        stage=INGESTION, provenance=Derived((class_cell,)),
        mode=Mode.CONCORD,
    )
    schema_fact = (
        "Page",
        (("book", (("optional", True), ("storage", "record"))),),
        "projection_complete",
    )
    schema_cell = book.post(
        SOURCE_RECORD_VIEW_SCHEMA, schema_row, schema_fact,
        stage=INGESTION, provenance=Derived((class_cell, field_cell)),
        mode=Mode.CONCORD,
    )
    record = {
        "identity": "Page",
        "fields": {
            "book": {
                "storage": "record", "record": "Book", "rank": 0,
                "mutable": False, "optional": True,
            },
        },
        "source_record_view_schema": schema_row,
    }
    return book, schema_row, (class_cell, field_cell, schema_cell), record


def _record_abi_project(record, *, parameter_record_abi=None):
    import networkx as nx

    body_graph = nx.DiGraph()
    body_graph.graph.update({
        "function_name": "thaw",
        "program_abi": {
            "records": {str(record["identity"]): record},
            "bindings": [], "values": {},
        },
    })
    if parameter_record_abi is not None:
        body_graph.graph["parameter_record_abi"] = parameter_record_abi
    body = SimpleNamespace(G=body_graph)
    table = SimpleNamespace(entry=lambda _reference: SimpleNamespace(
        graph=body, qualified_name="compiler_probe.thaw",
    ))
    return SimpleNamespace(function_table=table, G=SimpleNamespace(graph={}))


def test_source_acceptance_projects_record_declarations_named_by_program_abi():
    """A ProgramABI record names its ``source_record_view_schema`` row by
    key, not by Ref: the worker reads the schema cell and the field
    declaration cells back from that row (an optional field's presence
    Input is posted DERIVED from its ``class_field_declaration`` cell), so
    the cut's book carries them.  Dropping them left the worker a receipt
    naming rows its book did not hold, and the presence Input it then
    added had no identity row (``node_identity_cell`` refused the read)."""
    from src.compiler.concordance_declarations import (
        CLASS_DECLARATION,
        CLASS_FIELD_DECLARATION,
        SOURCE_RECORD_VIEW_SCHEMA,
    )
    from src.compiler.frame_identity_book import (
        _record_field_declaration_cell,
    )
    from src.compiler.identity_concordance import (
        begin_identity_book,
        end_identity_book,
    )

    book, schema_row, (class_cell, field_cell, schema_cell), record = (
        _record_declaration_book()
    )
    graph = _record_abi_project(record)

    projected = project_process_graph_acceptance(graph, (0,), book=book)

    assert projected.latest_ref(SOURCE_RECORD_VIEW_SCHEMA, schema_row) == (
        schema_cell
    )
    assert projected.latest_ref(CLASS_DECLARATION, schema_row) == class_cell
    assert projected.latest_ref(
        CLASS_FIELD_DECLARATION, (*schema_row, "book"),
    ) == field_cell
    assert projected.stamp_of(field_cell) == book.stamp_of(field_cell)
    _book, token = begin_identity_book(projected)
    try:
        assert _record_field_declaration_cell(record, "book") == field_cell
    finally:
        end_identity_book(token)


def test_source_acceptance_projects_record_declarations_of_parameter_abi():
    from src.compiler.concordance_declarations import CLASS_FIELD_DECLARATION

    book, schema_row, (_class_cell, field_cell, _schema_cell), record = (
        _record_declaration_book()
    )
    unrelated = {"identity": "Other", "fields": {}}
    graph = _record_abi_project(unrelated, parameter_record_abi={
        "page": record,
    })

    projected = project_process_graph_acceptance(graph, (0,), book=book)

    assert projected.latest_ref(
        CLASS_FIELD_DECLARATION, (*schema_row, "book"),
    ) == field_cell


def test_source_acceptance_refuses_a_record_naming_a_schema_the_owner_lacks():
    import pytest

    book, _schema_row, _cells, record = _record_declaration_book()
    record = {**record, "source_record_view_schema": ("compiler_probe", "Gone")}
    graph = _record_abi_project(record)

    with pytest.raises(ValueError, match="names no source record view schema"):
        project_process_graph_acceptance(graph, (0,), book=book)


def test_source_acceptance_projects_sort_contract_carried_by_loop_effect():
    import networkx as nx

    from src.compiler.concordance_declarations import (
        INGESTION,
        INGESTION_VALUE,
        INGEST_SOURCE,
        REDUCTION,
        SOURCE_SORT_CONTRACT,
        NodeFact,
        SourceSortContract,
    )
    from src.compiler.identity_concordance import (
        Derived,
        IdentityBook,
        Mode,
        Novel,
    )

    scope = ("compiler_probe", "loop_sort_rows")
    ingestion_scope = ("ingestion:loop-sort-rows", 0)
    book = IdentityBook()
    source = book.post(
        INGESTION_VALUE,
        (ingestion_scope, 1),
        NodeFact("Call", "sort", "rows.sort"),
        stage=INGESTION,
        provenance=Novel(INGEST_SOURCE, ()),
        mode=Mode.CONCORD,
    )
    row = (scope, 1)
    contract = SourceSortContract(
        "sort_key_mapping_getitem", (2,), 0, False, 3,
    )
    cell = book.post(
        SOURCE_SORT_CONTRACT, row, contract,
        stage=REDUCTION, provenance=Derived((source,)),
        mode=Mode.CONCORD,
    )
    body_graph = nx.DiGraph()
    body_graph.graph.update({
        "authored_function_identity": scope,
        "function_name": "loop_sort_rows",
    })
    body_graph.add_node(
        10, type="For", value_id=10, source_cell=source,
        attributes={
            "loop_state_effects": ({
                "state_name": "rows",
                "operator": "sort",
                "source_contract_cell": cell,
            },),
        },
    )
    body = SimpleNamespace(G=body_graph)
    table = SimpleNamespace(entry=lambda _reference: SimpleNamespace(
        graph=body, qualified_name="compiler_probe.loop_sort_rows",
    ))
    graph = SimpleNamespace(function_table=table, G=SimpleNamespace(graph={}))

    projected = project_process_graph_acceptance(graph, (0,), book=book)

    assert projected.page(SOURCE_SORT_CONTRACT.name).latest(row) == contract
    assert projected.stamp_of(cell) == book.stamp_of(cell)


def test_source_acceptance_projects_lexical_read_edge_identities():
    import networkx as nx

    from src.compiler.concordance_declarations import (
        INGESTION,
        INGESTION_VALUE,
        INGEST_SOURCE,
        LEXICAL_READ_BINDING,
        OPERAND_POSITION,
        NodeFact,
    )
    from src.compiler.identity_concordance import (
        Derived,
        IdentityBook,
        Mode,
        Novel,
    )

    scope = ("lexical_reads:compiler_probe.reader", 0)
    ingestion_scope = ("ingestion:reader", 0)
    book = IdentityBook()
    source = book.post(
        INGESTION_VALUE,
        (ingestion_scope, 1),
        NodeFact("Name", "input", "value"),
        stage=INGESTION,
        provenance=Novel(INGEST_SOURCE, ()),
        mode=Mode.CONCORD,
    )
    read = book.post(
        LEXICAL_READ_BINDING,
        (scope, 2, "lhs", 0),
        "value",
        stage=OPERAND_POSITION,
        provenance=Derived((source,)),
        mode=Mode.CONCORD,
    )
    body_graph = nx.DiGraph()
    body_graph.graph.update({
        "lexical_read_scope": scope,
        "function_name": "reader",
    })
    body_graph.add_node(1, type="Input", value_id=1, source_cell=source)
    body = SimpleNamespace(G=body_graph)
    table = SimpleNamespace(entry=lambda _reference: SimpleNamespace(
        graph=body,
        qualified_name="compiler_probe.reader",
    ))
    graph = SimpleNamespace(function_table=table, G=SimpleNamespace(graph={}))

    projected = project_process_graph_acceptance(graph, (0,), book=book)

    assert projected.page(LEXICAL_READ_BINDING.name).latest(
        (scope, 2, "lhs", 0)
    ) == "value"
    assert projected.stamp_of(read) == book.stamp_of(read)
    assert projected.stamp_of(source) == book.stamp_of(source)


def test_public_compiler_preserves_module_context_for_relative_imports(
    tmp_path, monkeypatch,
):
    package = tmp_path / "compiler_probe"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    helper_path = package / "helper.py"
    helper_path.write_text(
        "def imported_step(value):\n"
        "    return value + 1\n",
        encoding="utf-8",
    )
    source = (
        "from .helper import imported_step\n\n"
        "def target(value):\n"
        "    return imported_step(value)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    policy = ExtractionContract(
        "extraction_contracts/program_extraction.yaml"
    ).with_sources((("compiler_probe.helper", helper_path),))
    observed = {}

    lower_ast_source_to_ssa(
        source,
        "target",
        source_module="compiler_probe.target",
        python_package="compiler_probe",
        extraction_contract=policy,
        stop_after_compilation_unit_plan=True,
        compilation_unit_plan_sink=lambda plan: observed.setdefault(
            "plan", plan
        ),
        resolved_process_graph_sink=lambda graph: observed.setdefault(
            "graph", graph
        ),
    )

    target = observed["graph"].function_table.entry("target").graph
    call = next(
        data
        for _node_id, data in target.G.nodes(data=True)
        if isinstance(data.get("expr_obj"), ast.Call)
    )
    assert "callee_ref" in call["attributes"]
    assert "external_callee_ref" not in call["attributes"]
    assert observed["graph"].function_table.reference("imported_step") is not None


def test_resolved_graph_bootstrap_reuses_source_loop_policy(monkeypatch):
    from src.compiler import fortran_c_shell as shell
    from src.compiler.work_contract import active_contract, scoped_work_contract

    ambient = active_contract()
    policy = replace(ambient, loops=replace(ambient.loops, unroll_limit=11))
    graphs = []
    with scoped_work_contract(policy):
        shell.lower_ast_source_to_ssa(
            "def target(value: int):\n    return value + 1\n",
            "target",
            extraction_contract=ExtractionContract(
                "extraction_contracts/program_extraction.yaml"
            ),
            stop_after_compilation_unit_plan=True,
            resolved_process_graph_sink=graphs.append,
        )

    graph = pickle.loads(pickle.dumps(graphs[0]))
    resumed = []

    def observe_policy(*args, **kwargs):
        resumed.append(active_contract().loops.unroll_limit)

    monkeypatch.setattr(shell, "_lower_resolved_process_graph_deployment", observe_policy)
    monkeypatch.setattr(shell, "_run_source_lowering", observe_policy)
    worker = replace(ambient, loops=replace(ambient.loops, unroll_limit=3))
    with scoped_work_contract(worker):
        shell.extract_resolved_process_graph_subdivision_programs(
            graph, {"function_references": (0,)}
        )
        shell.lower_resolved_process_graph_unit_to_ssa(graph, (0,))
        assert active_contract().loops.unroll_limit == 3
    assert resumed == [11, 11]


def test_source_pursued_captured_mapping_remains_runtime_storage(
    tmp_path, monkeypatch,
):
    package = tmp_path / "compiler_mapping_capture_probe"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    helper_path = package / "helper.py"
    helper_path.write_text(
        "def imported_step(_selection_trace=None):\n"
        "    if _selection_trace is None:\n"
        "        _selection_trace = {'sequence': 0}\n"
        "    trace = _selection_trace\n"
        "    def selection_event():\n"
        "        trace['sequence'] = int(trace.get('sequence', 0)) + 1\n"
        "        return trace['sequence']\n"
        "    return selection_event()\n",
        encoding="utf-8",
    )
    source = (
        "from .helper import imported_step\n\n"
        "def target():\n"
        "    return imported_step()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    policy = ExtractionContract(
        "extraction_contracts/program_extraction.yaml"
    ).with_sources((("compiler_mapping_capture_probe.helper", helper_path),))

    observed = {}
    lower_ast_source_to_ssa(
        source,
        "target",
        source_module="compiler_mapping_capture_probe.target",
        python_package="compiler_mapping_capture_probe",
        extraction_contract=policy,
        stop_after_compilation_unit_plan=True,
        compilation_unit_plan_sink=lambda plan: observed.setdefault(
            "plan", plan
        ),
        resolved_process_graph_sink=lambda graph: observed.setdefault(
            "graph", graph
        ),
    )

    selection_event = observed["graph"].function_table.entry(
        "selection_event"
    ).graph
    store = next(
        data
        for _node_id, data in selection_event.G.nodes(data=True)
        if data.get("type") == "IndexedStore"
    )
    base = next(
        parent
        for parent, role in store.get("parents", ())
        if role == "base"
    )
    base_data = selection_event.G.nodes[base]
    assert base_data.get("type") == "Input"
    assert base_data["attributes"]["binding_name"] == "trace"
    assert base_data["attributes"]["aggregate_kind"] == "dict"


def test_project_worker_hands_its_resolved_module_context_to_ingestion(
    tmp_path, monkeypatch,
):
    package = tmp_path / "compiler_worker_probe"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    source_path = package / "target.py"
    source_path.write_text(
        "def target(value):\n"
        "    return value + 1\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    observed = {}

    def lower(_source, _entrypoint, **options):
        observed.update(options)
        options["compile_progress_state_sink"]({
            "status": "running",
            "stage_number": 3,
            "stage_count": 10,
            "stage_key": "topology-reduction",
            "stage_label": "topology reduction",
            "substage": "",
            "stages": [],
        })
        options["compilation_unit_plan_sink"]({
            "schema": "turing.compilation-unit-plan.v1",
            "units": (),
        })
        options["resolved_process_graph_sink"](
            SimpleNamespace(module_context_probe=True)
        )
        return None, {}, ()

    monkeypatch.setattr(
        "src.compiler.fortran_c_shell.lower_ast_source_to_ssa", lower,
    )

    compile_project_call(
        source_path,
        "target",
        tmp_path / "product",
        plan_only=True,
    )

    assert observed["source_module"] == "compiler_worker_probe.target"
    assert observed["python_package"] == "compiler_worker_probe"
    assert observed["extraction_contract"].declared_sources == {
        source_path.resolve(): "compiler_worker_probe.target",
    }
    current = json.loads(
        (tmp_path / "product" / "compile-progress.json").read_text()
    )["current"]
    assert current["compiler"]["stage_key"] == "topology-reduction"
    assert current["compiler"]["stage_count"] == 10


def test_discarded_graph_progress_does_not_measure_process_memory(tmp_path, monkeypatch):
    source = tmp_path / "source.py"
    source.write_text("def target(value):\n    return value\n", encoding="utf-8")
    measurements = []
    messages = []

    def memory(pid):
        measurements.append(pid)
        return 123456

    def lower(_source, _entrypoint, **options):
        report = options["progress"]
        before = len(measurements)
        for index in range(1, 1001):
            report(f"[graph-build #{index}] source node")
        assert len(measurements) == before
        report("source closure complete")
        assert len(measurements) == before + 1
        options["resolved_process_graph_sink"](SimpleNamespace())
        return None, {}, ()

    monkeypatch.setattr("src.compiler.project_compilation_product.resident_bytes", memory)
    monkeypatch.setattr("src.compiler.project_compilation_product.time.perf_counter", lambda: 0.5)
    monkeypatch.setattr("src.compiler.fortran_c_shell.lower_ast_source_to_ssa", lower)
    compile_project_call(source, "target", tmp_path / "product", plan_only=True,
                         progress=messages.append)
    assert "[graph-build #1000] source node" in messages
    receipt = json.loads((tmp_path / "product" / "compile-progress.json").read_text())
    assert any(event["message"] == "source closure complete"
               and event["resident_bytes"] == 123456 for event in receipt["events"])


def test_project_unit_recognizes_exact_lowered_closure_formals(tmp_path):
    source = tmp_path / "closure.py"
    source.write_text(
        "def outer(captured):\n"
        "    def inner(x):\n"
        "        return x + captured\n"
        "    return inner\n", encoding="utf-8",
    )
    receipt = compile_project_call(
        source, "outer.<locals>.inner", tmp_path / "unit", progress_bars=False,
    )
    assert receipt["root_parameter_accounting"]["missing_lexical_captures"] == []
    assert receipt["root_semantic_accounting"]["unexplained_root_argument_ids"] == []
    assert receipt["repository_ssa_complete"]
    from src.compiler.ssa_llvm_backend import (
        emit_ssa_function_to_llvm, compile_artifact, prepare_artifact_execution,
    )
    module, outputs, exports = pickle.loads(
        (tmp_path / "unit/repository-ssa.pkl").read_bytes()
    )
    function = module.functions[exports[0]]
    x_id = dict(function.metadata["parameter_names"])["x"]
    capture_id = function.metadata["closure_formals"][0]["value_id"]
    artifact = compile_artifact(
        emit_ssa_function_to_llvm(module, exports[0]), directory=tmp_path / "native",
    )
    namespace = {}
    exec(source.read_text(), namespace)
    for x, captured in ((2.0, 3.0), (-7.5, 1.25), (0.0, -4.0)):
        execution = prepare_artifact_execution(
            artifact, {x_id: x, capture_id: captured},
        ).run()
        actual = execution.buffers[outputs[function.name][0].id].reshape(-1)[0]
        assert actual == namespace["outer"](captured)(x)


def test_stale_closure_receipt_does_not_explain_another_argument():
    import src.compiler.project_compilation_product as product
    function = SimpleNamespace(
        args=(SimpleNamespace(id=1, accounting={}),),
        metadata={"closure_formals": ({
            "name": "captured", "value_id": 99,
            "priority": "exact_source_capture_identity",
        },)},
    )
    assert product._represented_closure_formals(function) == ()
    assert product._unexplained_root_argument_ids(function) == (1,)


def test_bootstrap_report_declared_callback_is_complete_contract_edge(tmp_path):
    source = (Path(__file__).resolve().parents[1] / "src/common/tensors/"
              "accelerator_backends/aot_compile.py")
    receipt = compile_project_call(
        source, "_lower_process_graph_to_compilation.<locals>._report",
        tmp_path / "report", progress_bars=False,
    )
    assert receipt["root_parameter_accounting"]["missing_lexical_captures"] == []
    assert receipt["root_parameter_accounting"]["missing_used_parameters"] == []
    assert receipt["root_semantic_accounting"]["unexplained_root_argument_ids"] == []
    accounting = receipt["extraction_boundary_accounting"]
    assert accounting["unresolved_call_records"] == ()
    assert len(accounting["contracted_unresolved_call_records"]) == 1
    assert accounting["contracted_unresolved_call_records"][0]["callee"] == "progress"
    assert receipt["repository_ssa_complete"]


def test_bootstrap_region_feed_closure_uses_declared_nested_table_abi(tmp_path):
    source = (Path(__file__).resolve().parents[1] / "src/common/tensors/"
              "accelerator_backends/aot_compile.py")
    receipt = compile_project_call(
        source,
        "_lower_process_graph_to_compilation.<locals>.close_region_feed_set",
        tmp_path / "region-feeds",
        progress_bars=False,
    )
    assert receipt["root_parameter_accounting"]["missing_used_parameters"] == []
    assert receipt["root_semantic_accounting"]["unexplained_root_argument_ids"] == []
    assert receipt["repository_ssa_complete"]


def test_bootstrap_aot_boundary_reads_published_hierarchy_records():
    source = (Path(__file__).resolve().parents[1] / "src/common/tensors/"
              "accelerator_backends/aot_compile.py").read_text(encoding="utf-8")
    qualified_names = {
        call.qualified_name for call in discover_authored_calls(source)
    }
    assert (
        "_lower_process_graph_to_compilation.<locals>.collect_hierarchy_values"
        not in qualified_names
    )
    assert (
        "_lower_process_graph_to_compilation.<locals>.rooted_attribute_path"
        not in qualified_names
    )


def test_unplanned_callable_capture_cannot_publish_a_complete_no_argument_body(tmp_path):
    source = tmp_path / "callback.py"
    source.write_text(
        "def outer(callback):\n"
        "    def inner():\n"
        "        if callback is not None:\n"
        "            callback()\n"
        "    return inner\n", encoding="utf-8",
    )
    receipt = compile_project_call(
        source, "outer.<locals>.inner", tmp_path / "unit", progress_bars=False,
    )
    assert not receipt["repository_ssa_complete"]
    unresolved = receipt["extraction_boundary_accounting"]["unresolved_call_records"]
    assert len(unresolved) == 1
    assert unresolved[0]["callee"] == "callback"


def test_completed_unit_reports_its_compiler_stage_without_event_name_collision(
    tmp_path, monkeypatch,
):
    source = tmp_path / "source.py"
    source.write_text("def target(value):\n    return value\n", encoding="utf-8")

    class FinishedWorker:
        pid = 41
        returncode = 0
        stdout = ()

        def __init__(self, command, **_kwargs):
            output = Path(command[command.index("--output") + 1])
            output.mkdir(parents=True, exist_ok=True)
            (output / "unit.json").write_text(json.dumps({
                "artifact": "repository-ssa.pkl",
                "exports": ["target"],
                "repository_ssa_complete": True,
                "source_region_integrals": [],
            }), encoding="utf-8")
            (output / "compile-progress.json").write_text(json.dumps({
                "current": {
                    "compiler": {
                        "stage_number": 10,
                        "stage_count": 10,
                        "stage_label": "pre-native repairs",
                        "stages": [],
                    },
                },
            }), encoding="utf-8")

        def poll(self):
            return self.returncode

    monkeypatch.setattr(
        "src.compiler.project_compilation_product.subprocess.Popen",
        FinishedWorker,
    )
    monkeypatch.setattr(
        "src.compiler.project_compilation_product.process_memory_bytes",
        lambda _pid: (0, 0),
    )
    events = []

    manifest = compile_project_product(
        source,
        tmp_path / "product",
        entries=("target",),
        extraction_contract=None,
        jobs=1,
        progress=events.append,
    )

    complete = next(event for event in events if event["stage"] == "unit_complete")
    assert complete["qualified_name"] == "target"
    assert complete["compiler_stage"]["compiler"]["stage_count"] == 10
    assert manifest["units"][0]["stage"] == complete["compiler_stage"]


def test_worker_memory_budget_regulates_worker_without_terminating_it(
    tmp_path, monkeypatch,
):
    source = tmp_path / "source.py"
    source.write_text("def target(value):\n    return value\n", encoding="utf-8")
    observed = {}

    class FinishingWorker:
        pid = 42
        stdout = ()

        def __init__(self, command, **kwargs):
            self.returncode = None
            self.poll_count = 0
            observed["environment"] = kwargs["env"]
            output = Path(command[command.index("--output") + 1])
            output.mkdir(parents=True, exist_ok=True)
            (output / "unit.json").write_text(json.dumps({
                "artifact": "repository-ssa.pkl",
                "exports": ["target"],
                "repository_ssa_complete": True,
                "source_region_integrals": [],
            }), encoding="utf-8")

        def poll(self):
            self.poll_count += 1
            if self.poll_count >= 2:
                self.returncode = 0
            return self.returncode

        def terminate(self):
            raise AssertionError("memory budgets must not terminate workers")

    monkeypatch.setattr(
        "src.compiler.project_compilation_product.subprocess.Popen",
        FinishingWorker,
    )
    monkeypatch.setattr(
        "src.compiler.project_compilation_product.process_memory_bytes",
        lambda _pid: (2, 2),
    )

    manifest = compile_project_product(
        source,
        tmp_path / "product",
        entries=("target",),
        extraction_contract=None,
        jobs=1,
        max_worker_memory_bytes=1,
    )

    assert manifest["units"][0]["status"] == "complete"
    assert observed["environment"]["TURING_MEMORY_BUDGET_BYTES"] == "1"


def test_compiler_toolchain_fingerprint_is_deterministic_and_auditable():
    first = compiler_toolchain_fingerprint()
    second = compiler_toolchain_fingerprint()

    assert first == second
    assert len(first["sha256"]) == 64
    paths = [item["path"] for item in first["files"]]
    assert paths == sorted(paths)
    assert "src/compiler/precompile_to_ssa.py" in paths
    assert "src/compiler/ssa_record_return_state.py" in paths
    assert "src/common/tensors/topological_reducer.py" in paths
    assert {
        "src/transmogrifier/graph/node_special_cases.py",
        "src/compiler/glsl_deployment_strategy.py",
        "src/compiler/ssa_c_backend.py",
        "src/common/tensors/accelerator_backends/c_backend/turing_pool.c",
        "src/common/tensors/accelerator_backends/c_backend/turing_pool.h",
    } <= set(paths)


def test_authored_call_discovery_excludes_declarations_without_python_jobs():
    source = (
        "from typing import Protocol\n\n"
        "class Surface(Protocol):\n"
        "    def ellipsis_only(self) -> bool: ...\n\n"
        "    def pass_only(self):\n"
        "        'declaration docstring'\n"
        "        pass\n\n"
        "    def implemented(self):\n"
        "        return 1\n\n"
        "def module_function():\n"
        "    return 2\n\n"
        "def concrete_no_op():\n"
        "    pass\n"
    )

    assert [call.qualified_name for call in discover_authored_calls(source)] == [
        "Surface.implemented",
        "concrete_no_op",
        "module_function",
    ]


def test_authored_closure_contract_distinguishes_captures_from_globals():
    source = (
        "GLOBAL = 3\n\n"
        "def outer(value):\n"
        "    offset = value + 1\n"
        "    def inner(scale):\n"
        "        return offset * scale + GLOBAL\n"
        "    return inner\n"
    )

    assert authored_closure_contract(
        source, "outer.<locals>.inner",
    ) == {"captures": ["offset"]}
    assert authored_closure_contract(source, "outer") == {"captures": []}


def test_resolved_unit_refuses_a_stale_compiler_toolchain_plan(tmp_path):
    graph_path = tmp_path / "graph.pkl"
    graph_path.write_bytes(b"not reached")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({
        "schema": "turing.compilation-unit-plan.v1",
        "compiler_toolchain": {
            "schema": "turing.compiler-toolchain-fingerprint.v1",
            "sha256": "0" * 64,
            "files": [],
        },
        "units": [{
            "function_references": [1],
            "qualified_names": ["Compiler.stage"],
        }],
    }), encoding="utf-8")

    try:
        compile_resolved_process_graph_unit(
            graph_path, plan_path, 0, tmp_path / "output",
        )
    except ValueError as error:
        assert "compiler toolchain changed" in str(error)
    else:
        raise AssertionError("stale compiler plan was accepted")


def test_bootstrap_pickle_artifacts_compose_bytes_boundaries_without_with_in_loops(
    tmp_path,
):
    from src.compiler import project_compilation_product as product

    artifact = tmp_path / "artifact.pkl"
    expected = {"native": [1, 2, 3]}
    product._dump_pickle_artifact(artifact, expected)
    assert product._load_pickle_artifact(artifact) == expected

    for function in (
        product.compile_resolved_process_graph_unit,
        product.compile_process_graph_subdivision_integral,
    ):
        tree = ast.parse(inspect.getsource(function))
        assert not any(
            isinstance(descendant, (ast.With, ast.AsyncWith))
            for loop in ast.walk(tree)
            if isinstance(loop, (ast.For, ast.AsyncFor, ast.While))
            for descendant in ast.walk(loop)
        )


def test_empty_subdivision_plan_seals_a_bounded_product(tmp_path):
    plan_path = tmp_path / "subdivision-integrals.json"
    plan_path.write_text(json.dumps({
        "schema": "turing.process-graph-subdivision-plan.v1",
        "integrals": [],
    }), encoding="utf-8")

    manifest = compile_process_graph_subdivision_plan(
        plan_path, tmp_path / "product", jobs=2,
    )

    assert manifest["integrals"] == []
    assert manifest["counts"] == {
        "compiled-unverified": 0,
        "partial": 0,
        "source-only": 0,
        "failed": 0,
    }
    assert manifest["subdivision_integral_count"] == 0
    assert json.loads(
        (tmp_path / "product" / "manifest.json").read_text(encoding="utf-8")
    ) == manifest


@pytest.mark.parametrize("resume_refusal", (False, True))
def test_compiler_creep_crawls_nested_plans_and_stops_repeated_cut(
    tmp_path, monkeypatch, resume_refusal,
):
    graph = tmp_path / "resolved.pkl"
    graph.write_bytes(b"resolved")
    plan = tmp_path / "units.json"
    plan.write_text(json.dumps({
        "schema": "turing.compilation-unit-plan.v1",
        "units": [{"qualified_names": ["Compiler.root"]}],
    }), encoding="utf-8")
    child = {
        "schema": "turing.process-graph-subdivision-plan.v1",
        "resolved_process_graph": graph.as_posix(),
        "resolved_process_graph_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
        "process_graph_unit_plan": plan.as_posix(),
        "process_graph_unit_plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
        "integrals": [{
            "identity_token_chain": [
                "process-graph-subdivision", "Compiler.root",
                "function-shell",
            ],
            "qualified_names": ["Compiler.root"],
        }],
    }
    calls = []

    def write_json(path, value):
        path.write_text(
            json.dumps(value), encoding="utf-8", newline="\n",
        )

    def resolved(_graph, _plan, output, **_kwargs):
        calls.append("resolved")
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "subdivision-integrals.json", child)
        return {
            "counts": {"failed": 1},
            "units": [{"status": "failed"}],
            "subdivision_integral_count": 1,
            "subdivision_integrals": "subdivision-integrals.json",
        }

    def subdivision(_plan, output, **_kwargs):
        calls.append("subdivision")
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "subdivision-integrals.json", child)
        return {
            "counts": {"verified": 1},
            "integrals": [{
                "status": "verified",
                "qualified_names": ["Compiler.root"],
                "integral": child["integrals"][0],
            }],
            "subdivision_integral_count": 1,
            "subdivision_integrals": "subdivision-integrals.json",
        }

    monkeypatch.setattr(
        "src.compiler.project_compilation_product."
        "compile_resolved_process_graph_plan",
        resolved,
    )
    monkeypatch.setattr(
        "src.compiler.project_compilation_product."
        "compile_process_graph_subdivision_plan",
        subdivision,
    )

    refusal = tmp_path / "published-subdivision.json"
    write_json(refusal, child)
    manifest = compile_process_graph_creep(
        graph, plan, tmp_path / "creep", max_subdivision_depth=8,
        initial_subdivision_plan=refusal if resume_refusal else None,
    )

    assert calls == (["subdivision"] if resume_refusal else ["resolved", "subdivision"])
    assert len(manifest["rounds"]) == len(calls)
    assert len(manifest["verified_products"]) == 1
    assert manifest["fixed_points"][0]["kind"] == (
        "repeated-subdivision-plan"
    )
    assert manifest["status"] == "frontier"
    assert json.loads(
        (tmp_path / "creep" / "manifest.json").read_text(encoding="utf-8")
    ) == manifest
    graph.write_bytes(b"changed graph")
    with pytest.raises(ValueError, match="initial subdivision plan disagrees with resolved_process_graph"):
        compile_process_graph_creep(
            graph, plan, tmp_path / "bad-resume", initial_subdivision_plan=refusal,
        )


def test_project_bootstrap_creep_feeds_only_newly_verified_products(
    tmp_path, monkeypatch,
):
    source = tmp_path / "compiler_part.py"
    source.write_text("def leaf(value):\n    return value + 1\n", encoding="utf-8")
    calls = []

    def compile_round(_source, output, **kwargs):
        round_index = len(calls)
        calls.append({
            "output": output,
            "bootstrap_products": tuple(kwargs["bootstrap_products"]),
            "seed_product": kwargs["seed_product"],
            "emit_native": kwargs["emit_native"],
        })
        verified = round_index == 0
        return {
            "units": [{
                "qualified_name": "leaf",
                "status": "complete" if verified else "partial",
                "source_region_integrals": [],
            }],
            "automatic_native_verification": [{
                "qualified_name": "leaf",
                "status": "verified" if verified else "unsupported",
            }],
            "creep_frontier": [],
        }

    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_project_product",
        compile_round,
    )
    monkeypatch.setattr(
        "src.compiler.compiler_bootstrap_runtime."
        "publish_compiler_bootstrap_products",
        lambda _paths: tmp_path / "registry.json",
    )
    monkeypatch.setattr(
        "src.compiler.compiler_bootstrap_runtime."
        "activate_compiler_bootstrap_products",
        lambda _paths: (SimpleNamespace(
            qualified_name="leaf",
            status="verified",
            native_probe_count=3,
            fallback_probe_count=0,
        ),),
    )

    prior_seed = tmp_path / "previous-generation"
    manifest = compile_project_bootstrap_creep(
        source, tmp_path / "creep", seed_product=prior_seed,
        max_rounds=8,
    )

    assert len(calls) == 2
    assert calls[0]["bootstrap_products"] == ()
    assert calls[0]["emit_native"] is True
    assert calls[0]["seed_product"] == prior_seed.resolve()
    assert calls[1]["bootstrap_products"] == (
        (tmp_path / "creep" / "round_000").resolve(),
    )
    assert calls[1]["seed_product"] == (
        tmp_path / "creep" / "round_000"
    ).resolve()
    assert manifest["installed_qualified_names"] == ["leaf"]
    assert manifest["fixed_point"]["kind"] == "no-new-proven-deployments"


def test_project_bootstrap_records_a_complete_python_fallback_frontier(
    tmp_path, monkeypatch,
):
    source = tmp_path / "compiler_part.py"
    source.write_text("def leaf(value):\n    return value + 1\n", encoding="utf-8")

    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_project_product",
        lambda _source, _output, **_kwargs: {
            "units": [{
                "qualified_name": "leaf",
                "status": "complete",
                "source_region_integrals": [],
            }],
            "automatic_native_verification": [{
                "qualified_name": "leaf",
                "status": "unsupported",
                "reason": "ABI not implemented",
            }],
            "creep_frontier": [],
        },
    )
    monkeypatch.setattr(
        "src.compiler.compiler_bootstrap_runtime."
        "activate_compiler_bootstrap_products",
        lambda _paths: (),
    )

    manifest = compile_project_bootstrap_creep(
        source, tmp_path / "creep", max_rounds=1,
    )

    frontier = json.loads((
        tmp_path / "creep" / "round_000" / "native-installation-frontier.json"
    ).read_text(encoding="utf-8"))
    assert frontier["status"] == "frontier"
    assert frontier["completed_qualified_names"] == ["leaf"]
    assert frontier["failures"] == [{
        "qualified_name": "leaf",
        "stage": "native-verification",
        "reason": "ABI not implemented",
    }]
    assert manifest["status"] == "frontier"
    progress = json.loads(
        (tmp_path / "creep" / "creep-progress.json").read_text(encoding="utf-8")
    )
    assert progress["status"] == "frontier"


def test_project_bootstrap_installs_an_independent_unit_past_a_failed_unit(
    tmp_path, monkeypatch,
):
    source = tmp_path / "compiler_part.py"
    source.write_text("def root(value):\n    return value\n", encoding="utf-8")
    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_project_product",
        lambda _source, _output, **_kwargs: {
            "units": [{
                "qualified_name": "root",
                "status": "failed",
                "error_type": "ValueError",
                "error": "semantic boundary was not lowered",
            }, {
                "qualified_name": "independent",
                "status": "complete",
                "source_region_integrals": [],
            }],
            "automatic_native_verification": [{
                "qualified_name": "independent",
                "status": "verified",
            }],
            "creep_frontier": [{"qualified_name": "root"}],
        },
    )
    monkeypatch.setattr(
        "src.compiler.compiler_bootstrap_runtime."
        "activate_compiler_bootstrap_products",
        lambda _paths: (SimpleNamespace(
            qualified_name="independent",
            status="verified",
            native_probe_count=2,
            fallback_probe_count=0,
        ),),
    )
    monkeypatch.setattr(
        "src.compiler.compiler_bootstrap_runtime."
        "publish_compiler_bootstrap_products",
        lambda _paths: tmp_path / "registry.json",
    )

    manifest = compile_project_bootstrap_creep(
        source, tmp_path / "creep", max_rounds=1,
    )

    assert manifest["installed_qualified_names"] == ["independent"]
    assert manifest["rounds"][0]["continuation_failures"] == [{
        "qualified_name": "root",
        "stage": "compiler-unit",
        "reason": "ValueError: semantic boundary was not lowered",
    }]


def test_project_bootstrap_classifies_incomplete_ssa_lowering_separately(
    tmp_path, monkeypatch,
):
    source = tmp_path / "compiler_part.py"
    source.write_text("def root(value):\n    return value\n", encoding="utf-8")
    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_project_product",
        lambda _source, _output, **_kwargs: {
            "units": [{
                "qualified_name": "root",
                "status": "failed",
                "error_type": "SSALoweringIncompleteError",
                "error": "whole-object SSA lowering is incomplete",
                "frontier_kind": "ssa-lowering-incomplete",
                "lowering_stage": "backend-neutral-ssa",
                "lowering_shortfall_count": 3,
                "lowering_shortfall_kinds": {
                    "mapping-update": 1,
                    "sequence-mutation-guard": 2,
                },
            }],
            "automatic_native_verification": [],
            "creep_frontier": [{"qualified_name": "root"}],
        },
    )

    manifest = compile_project_bootstrap_creep(
        source, tmp_path / "creep", max_rounds=1,
    )

    assert manifest["rounds"][0]["continuation_failures"] == [{
        "qualified_name": "root",
        "stage": "ssa-lowering",
        "frontier_kind": "ssa-lowering-incomplete",
        "reason": (
            "backend-neutral SSA lowering reported 3 unsupported mechanic(s)"
        ),
        "shortfall_count": 3,
        "shortfall_kinds": {
            "mapping-update": 1,
            "sequence-mutation-guard": 2,
        },
    }]


def test_project_bootstrap_crawls_a_structured_failed_subdivision(
    tmp_path, monkeypatch,
):
    source = tmp_path / "compiler_part.py"
    source.write_text("def root(value):\n    return value\n", encoding="utf-8")
    observed = []

    def compile_round(_source, output, **_kwargs):
        unit_root = output / "units" / "root"
        unit_root.mkdir(parents=True)
        (unit_root / "resolved-process-graph.pkl").write_bytes(b"graph")
        (unit_root / "process-graph-units.json").write_text(
            json.dumps({"units": [{"qualified_names": ["root"]}]}),
            encoding="utf-8",
        )
        return {
            "units": [{
                "qualified_name": "root",
                "status": "failed",
                "error_type": "CompilationSubdivisionRequired",
                "error": "source loop owner must remain around its regions",
                "frontier_kind": "compilation-subdivision-required",
                "path": "units/root",
                "process_graph_unit_plan": (
                    "units/root/process-graph-units.json"
                ),
            }],
            "automatic_native_verification": [],
            "creep_frontier": [{"qualified_name": "root"}],
        }

    def crawl(graph, plan, output, **_kwargs):
        observed.append((graph, plan, output))
        return {
            "status": "sealed",
            "verified_products": [],
            "fixed_points": [{"kind": "typed-child-frontier"}],
        }

    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_project_product",
        compile_round,
    )
    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_process_graph_creep",
        crawl,
    )

    manifest = compile_project_bootstrap_creep(
        source, tmp_path / "creep", max_rounds=1,
    )

    assert len(observed) == 1
    assert manifest["rounds"][0]["process_graph_creeps"][0]["status"] == (
        "sealed"
    )


def test_project_bootstrap_continues_after_one_subdivision_raises(
    tmp_path, monkeypatch,
):
    source = tmp_path / "compiler_part.py"
    source.write_text(
        "def first(value):\n    return value\n\n"
        "def second(value):\n    return value\n",
        encoding="utf-8",
    )

    def compile_round(_source, output, **_kwargs):
        units = []
        for name in ("first", "second"):
            unit_root = output / "units" / name
            unit_root.mkdir(parents=True)
            (unit_root / "resolved-process-graph.pkl").write_bytes(b"graph")
            (unit_root / "process-graph-units.json").write_text(
                "{}", encoding="utf-8",
            )
            units.append({
                "qualified_name": name,
                "status": "partial",
                "path": f"units/{name}",
                "process_graph_unit_plan": (
                    f"units/{name}/process-graph-units.json"
                ),
            })
        return {
            "units": units,
            "automatic_native_verification": [],
            "creep_frontier": [
                {"qualified_name": "first"},
                {"qualified_name": "second"},
            ],
        }

    observed = []

    def crawl(_graph, _plan, output, **_kwargs):
        observed.append(output.name)
        if output.name == "first":
            raise ValueError("first subdivision failed")
        return {"status": "sealed", "verified_products": [], "fixed_points": []}

    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_project_product",
        compile_round,
    )
    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_process_graph_creep",
        crawl,
    )

    manifest = compile_project_bootstrap_creep(
        source, tmp_path / "creep", max_rounds=1,
    )

    assert observed == ["first", "second"]
    creeps = manifest["rounds"][0]["process_graph_creeps"]
    assert [(item["qualified_name"], item["status"]) for item in creeps] == [
        ("first", "failed"),
        ("second", "sealed"),
    ]
    assert creeps[0]["error"] == "first subdivision failed"


def test_project_bootstrap_creep_automatically_crawls_partial_unit_plan(
    tmp_path, monkeypatch,
):
    source = tmp_path / "compiler_part.py"
    source.write_text("def root(value):\n    return value\n", encoding="utf-8")
    observed = []

    def compile_round(_source, output, **_kwargs):
        unit_root = output / "units" / "root"
        unit_root.mkdir(parents=True)
        (unit_root / "resolved-process-graph.pkl").write_bytes(b"graph")
        plan = unit_root / "process-graph-units.json"
        plan.write_text("{}", encoding="utf-8")
        return {
            "units": [{
                "qualified_name": "root",
                "status": "partial",
                "path": "units/root",
                "process_graph_unit_plan": (
                    "units/root/process-graph-units.json"
                ),
            }],
            "automatic_native_verification": [],
            "creep_frontier": [{"qualified_name": "root"}],
        }

    def crawl(graph, plan, output, **kwargs):
        observed.append((graph, plan, output, kwargs["bootstrap_products"]))
        return {
            "status": "frontier",
            "verified_products": [{"status": "verified"}],
            "fixed_points": [{"kind": "minimum-integral"}],
        }

    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_project_product",
        compile_round,
    )
    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_process_graph_creep",
        crawl,
    )

    manifest = compile_project_bootstrap_creep(
        source, tmp_path / "creep", max_rounds=4,
    )

    assert len(observed) == 1
    assert observed[0][0].name == "resolved-process-graph.pkl"
    assert observed[0][1].name == "process-graph-units.json"
    assert manifest["rounds"][0]["process_graph_creeps"] == [{
        "qualified_name": "root",
        "product": (
            tmp_path / "creep" / "round_000" / "process-graph-creeps"
            / encoded_call_name("root")
        ).as_posix(),
        "status": "frontier",
        "verified_product_count": 1,
        "fixed_point_count": 1,
    }]


def test_project_bootstrap_creep_crawls_strict_children_before_widening(
    tmp_path, monkeypatch,
):
    source = tmp_path / "compiler_part.py"
    source.write_text("def root(value):\n    return value\n", encoding="utf-8")

    def compile_round(_source, output, **_kwargs):
        unit_root = output / "units" / "root"
        unit_root.mkdir(parents=True)
        (unit_root / "resolved-process-graph.pkl").write_bytes(b"graph")
        (unit_root / "process-graph-units.json").write_text(
            json.dumps({"units": [{"qualified_names": ["leaf"]}, {
                "qualified_names": ["root"], "dependency_units": [0],
            }]}),
            encoding="utf-8",
        )
        return {
            "units": [{
                "qualified_name": "root",
                "status": "partial",
                "error_type": "ResourceLimitExceeded",
                "error": "unit exceeded 300.000s elapsed time",
                "path": "units/root",
                "process_graph_unit_plan": (
                    "units/root/process-graph-units.json"
                ),
            }],
            "automatic_native_verification": [],
            "creep_frontier": [{"qualified_name": "root"}],
        }

    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_project_product",
        compile_round,
    )
    observed = []

    def crawl(*args, **_kwargs):
        observed.append(args)
        return {"status": "sealed", "verified_products": [], "fixed_points": []}

    monkeypatch.setattr(
        "src.compiler.project_compilation_product.compile_process_graph_creep",
        crawl,
    )

    manifest = compile_project_bootstrap_creep(
        source, tmp_path / "creep", max_rounds=1,
    )

    assert len(observed) == 1
    assert manifest["rounds"][0]["process_graph_creeps"][0]["status"] == "sealed"


def test_process_graph_workers_wait_for_terminal_dependencies_not_success():
    units = (
        {"qualified_names": ["leaf"], "dependency_units": []},
        {"qualified_names": ["middle"], "dependency_units": [0]},
        {"qualified_names": ["other"], "dependency_units": []},
        {"qualified_names": ["root"], "dependency_units": [1, 2]},
    )
    records = [None, None, None, None]

    assert ready_process_graph_unit_indices(
        [0, 1, 2, 3], units, records,
    ) == (0, 2)

    # A partial terminal dependency still releases its caller. The caller
    # will retain authored source for it rather than linking an unsafe unit.
    records[0] = {"status": "partial"}
    assert ready_process_graph_unit_indices(
        [1, 2, 3], units, records,
    ) == (1, 2)

    records[1] = {"status": "verified"}
    records[2] = {"status": "failed"}
    assert ready_process_graph_unit_indices([3], units, records) == (3,)


def test_auto_schedule_uses_real_resolved_plan_width():
    units = (
        {"dependency_units": []},
        {"dependency_units": []},
        {"dependency_units": [0]},
        {"dependency_units": [1]},
        {"dependency_units": [2, 3]},
    )

    assert process_graph_plan_parallel_width(units) == 2
    assert process_graph_plan_parallel_width((
        {"dependency_units": []},
        {"dependency_units": [0]},
        {"dependency_units": [1]},
    )) == 1


def test_adaptive_worker_cap_tracks_availability_between_floor_and_ceiling():
    gib = 1 << 30
    options = {
        "configured_maximum": 10 * gib,
        "configured_minimum": 2 * gib,
        "system_reserve": 2 * gib,
        "measured_worker_bytes": 1 * gib,
    }

    assert adaptive_worker_memory_ceiling(
        **options, available_memory_bytes=9 * gib,
    ) == 8 * gib
    assert adaptive_worker_memory_ceiling(
        **options, available_memory_bytes=1 * gib,
    ) == 2 * gib
    assert adaptive_worker_memory_ceiling(
        **options, available_memory_bytes=20 * gib,
    ) == 10 * gib
    with pytest.raises(ValueError, match="maximum is below its minimum"):
        adaptive_worker_memory_ceiling(
            configured_maximum=1 * gib,
            configured_minimum=2 * gib,
            system_reserve=2 * gib,
            measured_worker_bytes=0,
            available_memory_bytes=20 * gib,
        )


def test_structured_refusals_publish_name_based_deterministic_integrals(tmp_path):
    graph = tmp_path / "resolved.pkl"
    unit_plan = tmp_path / "units.json"
    graph.write_bytes(b"resolved graph")
    unit_plan.write_text("{}", encoding="utf-8")
    records = ({
        "frontier_kind": "compilation-subdivision-required",
        "unit_index": 4,
        "unit": {
            "qualified_names": ["Compiler.lower"],
            "function_references": [92],
        },
        "subdivision_boundaries": [{
            "kind": "loop-control-owner",
            "loop_node_id": 33,
            "region_indices": [7, 2],
            "blockers": ["opaque-state-effect"],
        }],
    },)

    first = publish_process_graph_subdivision_plan(
        tmp_path / "first", records, graph, unit_plan,
    )
    second = publish_process_graph_subdivision_plan(
        tmp_path / "second", records, graph, unit_plan,
    )

    assert first == second
    integral, = first["integrals"]
    assert integral["identity_token_chain"] == [
        "process-graph-subdivision",
        "Compiler.lower",
        "loop-control-owner",
        "loop:33",
        "region:2",
        "region:7",
    ]
    assert integral["function_references"] == [92]
    assert integral["region_indices"] == [2, 7]
    assert json.loads(
        (tmp_path / "first" / "subdivision-integrals.json").read_text()
    ) == first


@pytest.mark.parametrize("member_indices", ([3], None))
def test_project_worker_publishes_structured_loop_subdivision(
    tmp_path, monkeypatch, member_indices,
):
    source = tmp_path / "source.py"
    source.write_text("def kernel():\n    return 1\n", encoding="utf-8")
    output = tmp_path / "worker"

    observed = {}

    def refuse(_source, _entry, directory, **kwargs):
        observed.update(kwargs)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "resolved-process-graph.pkl").write_bytes(b"graph")
        (directory / "process-graph-units.json").write_text(json.dumps({
            "schema": "turing.compilation-unit-plan.v1",
            "units": [{
                "qualified_names": ["kernel"],
                "function_references": [7],
                "dependency_units": [],
            }],
        }), encoding="utf-8")
        raise CompilationSubdivisionRequired(
            "retain source loop owner",
            boundaries=({
                "kind": "loop-control-owner",
                "loop_node_id": 11,
                **({"region_indices": member_indices} if member_indices is not None else {}),
                "blockers": ["With"],
                "function_reference": 7,
                "qualified_name": "kernel",
            },),
        )

    monkeypatch.setattr(
        compile_project_catalogue, "compile_project_call", refuse,
    )
    result = compile_project_catalogue.main([
        "--worker", "--source", str(source), "--entry", "kernel",
        "--output", str(output),
    ])

    assert result == 1
    assert observed["progress_bars"] is False
    failure = json.loads((output / "failure.json").read_text())
    assert failure["frontier_kind"] == "compilation-subdivision-required"
    plan = json.loads(
        (output / "subdivision-integrals.json").read_text()
    )
    integral, = plan["integrals"]
    assert integral["function_references"] == [7]
    if member_indices is None:
        assert "region_indices" not in integral
        assert "regions:owner" in integral["identity_token_chain"]
    else:
        assert integral["region_indices"] == member_indices
    assert integral["blockers"] == ["With"]


def test_project_worker_publishes_structured_ssa_lowering_frontier(
    tmp_path, monkeypatch,
):
    source = tmp_path / "source.py"
    source.write_text("def kernel():\n    return 1\n", encoding="utf-8")
    output = tmp_path / "worker"

    def refuse(_source, _entry, _directory, **_kwargs):
        raise SSALoweringIncompleteError((
            ("kernel", SSALoweringShortfall(
                domain="control",
                name="sequence-mutation-guard",
                location="kernel.body[2]",
                reason="mutation predicate is not exact",
            )),
            ("kernel", SSALoweringShortfall(
                domain="operator",
                name="mapping-update",
                location="kernel.body[4]",
                reason="fixed aggregate is absent",
            )),
        ))

    monkeypatch.setattr(
        compile_project_catalogue, "compile_project_call", refuse,
    )
    result = compile_project_catalogue.main([
        "--worker", "--source", str(source), "--entry", "kernel",
        "--output", str(output),
    ])

    assert result == 1
    failure = json.loads((output / "failure.json").read_text())
    assert failure["error_type"] == "SSALoweringIncompleteError"
    assert failure["frontier_kind"] == "ssa-lowering-incomplete"
    assert failure["lowering_stage"] == "backend-neutral-ssa"
    assert failure["lowering_shortfall_count"] == 2
    assert failure["lowering_shortfall_kinds"] == {
        "mapping-update": 1,
        "sequence-mutation-guard": 1,
    }
    assert failure["lowering_shortfalls"] == [{
        "symbol": "kernel",
        "domain": "control",
        "name": "sequence-mutation-guard",
        "location": "kernel.body[2]",
        "reason": "mutation predicate is not exact",
    }, {
        "symbol": "kernel",
        "domain": "operator",
        "name": "mapping-update",
        "location": "kernel.body[4]",
        "reason": "fixed aggregate is absent",
    }]


def test_subdivision_plan_uses_actual_fallback_owner_not_selected_parent(
    tmp_path,
):
    graph = tmp_path / "resolved.pkl"
    unit_plan = tmp_path / "units.json"
    graph.write_bytes(b"resolved graph")
    unit_plan.write_text(json.dumps({
        "schema": "turing.compilation-unit-plan.v1",
        "units": [
            {
                "qualified_names": ["Compiler.loop_leaf"],
                "function_references": [19],
                "dependency_units": [],
            },
            {
                "qualified_names": ["Compiler.parent"],
                "function_references": [29],
                "dependency_units": [0],
            },
        ],
    }), encoding="utf-8")
    record = {
        "frontier_kind": "compilation-subdivision-required",
        "unit_index": 1,
        "unit": {
            "qualified_names": ["Compiler.parent"],
            "function_references": [29],
        },
        "subdivision_boundaries": [{
            "kind": "loop-control-owner",
            "loop_node_id": 33,
            "region_indices": [0],
            "blockers": ["opaque-state-effect"],
            "function_reference": 19,
            "qualified_name": "Compiler.loop_leaf",
        }],
    }

    plan = publish_process_graph_subdivision_plan(
        tmp_path / "product", (record, record), graph, unit_plan,
    )

    integral, = plan["integrals"]
    assert integral["parent_unit_index"] == 0
    assert integral["function_references"] == [19]
    assert integral["qualified_names"] == ["Compiler.loop_leaf"]
    assert integral["identity_token_chain"] == [
        "process-graph-subdivision", "Compiler.loop_leaf",
        "loop-control-owner", "loop:33", "region:0",
    ]

    refused_dependency = {
        "function_reference": 19, "qualified_name": "Compiler.loop_leaf", "value_id": 5,
    }
    shell_boundary = {
        "kind": "function-shell",
        "function_reference": 29,
        "qualified_name": "Compiler.parent",
        "refused_dependency": refused_dependency,
        "blockers": ["dependency return has no physical type"],
    }
    shell_record = {**record, "subdivision_boundaries": [shell_boundary]}
    shell_plan = publish_process_graph_subdivision_plan(
        tmp_path / "shell", (shell_record, shell_record), graph, unit_plan,
    )
    shell, = shell_plan["integrals"]
    assert shell["function_references"] == [29]
    assert shell["refused_dependencies"] == [refused_dependency]
    assert shell["identity_token_chain"] == [
        "process-graph-subdivision", "Compiler.parent", "function-shell",
    ]

def test_automatic_dtype_cut_uses_loop_target_identity_and_deduplicates(tmp_path):
    import networkx as nx

    from src.compiler.glsl_deployment_strategy import _unsettled_loop_input_boundaries

    body = nx.DiGraph(function_ref=19)
    body.add_node(2, type="Input", attributes={"binding_kind": "loop", "binding_name": "item"})
    body.add_node(3, type="Input", attributes={"binding_kind": "loop", "binding_name": "item"})
    body.add_node(10, type="For", attributes={"loop_target_bindings": {"item": 2, "other": 3}})
    body.add_node(11, type="For", attributes={"loop_target_bindings": {"item": 4}})
    authored = SimpleNamespace(G=body)
    entry = SimpleNamespace(graph=authored, qualified_name="Compiler.loop_leaf")
    graph = SimpleNamespace(G=body.copy(), function_table=SimpleNamespace(entry={19: entry}.__getitem__))

    first = _unsettled_loop_input_boundaries(graph, 2, "untyped first input")
    second = _unsettled_loop_input_boundaries(graph, 3, "untyped second input")
    assert {item["kind"] for item in first} == {"loop-control-owner", "outside-loop"}
    assert all(item["loop_node_id"] == 10 and "region_indices" not in item for item in first)
    assert _unsettled_loop_input_boundaries(graph, 4, "not a known input") == ()
    graph.G.add_node(12, type="For", attributes={"loop_target_bindings": {"item": 2}})
    assert _unsettled_loop_input_boundaries(graph, 2, "ambiguous owner") == ()

    frozen = tmp_path / "resolved.pkl"
    unit_plan = tmp_path / "units.json"
    frozen.write_bytes(b"resolved graph")
    unit_plan.write_text(json.dumps({
        "schema": "turing.compilation-unit-plan.v1",
        "units": [{"qualified_names": ["Compiler.loop_leaf"], "function_references": [19]}],
    }), encoding="utf-8")
    failure = CompilationSubdivisionRequired("untyped loop", boundaries=first + second)
    plan = publish_process_graph_subdivision_plan(
        tmp_path / "product", (failure.to_failure_mapping(),), frozen, unit_plan,
    )
    assert len(plan["integrals"]) == 2
    for cut in plan["integrals"]:
        assert cut["function_references"] == [19]
        assert cut["refused_value_ids"] == [2, 3]
        assert cut["blockers"] == ["untyped first input", "untyped second input"]

    payload = nx.DiGraph()
    payload.add_node(3, attributes={
        "extraction_rule": "python-pickle-stream-is-a-tensor-payload",
    })
    payload_entry = SimpleNamespace(graph=SimpleNamespace(G=payload))
    body.graph["execution_contract"] = {
        "host_runtime": "python", "unlowered_behavior": "execute_in_python",
    }
    body.add_node(5, attributes={"callee_ref": 20})
    body.add_edges_from(((2, 5), (5, 10)))
    graph = SimpleNamespace(
        G=body.copy(),
        function_table=SimpleNamespace(entry={19: entry, 20: payload_entry}.__getitem__),
    )
    boundary, = _unsettled_loop_input_boundaries(graph, 2, "untyped host input")
    assert boundary["kind"] == "outside-loop"
    assert boundary["python_loop_effect_calls"] == [5]
    failure = CompilationSubdivisionRequired("untyped host loop", boundaries=(boundary,))
    host_plan = publish_process_graph_subdivision_plan(
        tmp_path / "host-product", (failure.to_failure_mapping(),), frozen, unit_plan,
    )
    assert [cut["kind"] for cut in host_plan["integrals"]] == ["outside-loop"]
    assert host_plan["integrals"][0]["python_loop_effect_calls"] == [5]
    body.graph["execution_contract"]["require_full_native"] = True
    assert {item["kind"] for item in _unsettled_loop_input_boundaries(graph, 2, "untyped input")} == {
        "loop-control-owner", "outside-loop",
    }


def test_resource_bound_scc_divides_into_name_correlated_function_shells(
    tmp_path,
):
    graph = tmp_path / "resolved.pkl"
    unit_plan = tmp_path / "units.json"
    graph.write_bytes(b"resolved graph")
    unit_plan.write_text(json.dumps({
        "schema": "turing.compilation-unit-plan.v1",
        "units": [{
            "qualified_names": ["Compiler.left", "Compiler.right"],
            "function_references": [31, 47],
            "dependency_units": [],
            "recursive": True,
        }],
    }), encoding="utf-8")
    record = {
        "status": "failed",
        "error_type": "ResourceLimitExceeded",
        "resource": "private-memory",
        "stage": {"phase": "deployment-instantiation"},
        "unit_index": 0,
        "unit": {
            "qualified_names": ["Compiler.left", "Compiler.right"],
            "function_references": [31, 47],
            "recursive": True,
        },
    }

    plan = publish_process_graph_subdivision_plan(
        tmp_path / "product", (record,), graph, unit_plan,
    )

    assert [item["identity_token_chain"] for item in plan["integrals"]] == [
        ["process-graph-subdivision", "Compiler.left", "function-shell"],
        ["process-graph-subdivision", "Compiler.right", "function-shell"],
    ]
    assert [item["function_references"] for item in plan["integrals"]] == [
        [31], [47],
    ]
    assert all(
        item["blockers"] == [
            "resource:private-memory", "phase:deployment-instantiation",
        ]
        for item in plan["integrals"]
    )


def test_authored_parameter_contract_distinguishes_used_and_unused_formals():
    contract = authored_parameter_contract("""
def outer(used, unused, *, keyword=1):
    def nested():
        return unused
    return used + keyword
""", "outer")

    assert contract == {
        "parameters": ["used", "unused", "keyword"],
        "used_parameters": ["used", "keyword"],
    }


def test_authored_definition_hash_ignores_sibling_edits_but_not_body_edits():
    first = "def selected(value):\n    return value + 1\n\ndef sibling():\n    return 2\n"
    sibling_changed = first.replace("return 2", "return 200")
    selected_changed = first.replace("value + 1", "value + 2")

    fingerprint = authored_definition_sha256(first, "selected")

    assert authored_definition_sha256(sibling_changed, "selected") == fingerprint
    assert authored_definition_sha256(selected_changed, "selected") != fingerprint
from src.transmogrifier.function_table import FunctionTable
from src.transmogrifier.ssa import IRModule


def test_native_emission_guard_rejects_unlowered_root_source_values():
    import src.compiler.project_compilation_product as product_module
    from src.transmogrifier.ssa import BasicBlock, Function

    module = IRModule(functions={
        "root": Function(
            "root",
            [],
            {"entry": BasicBlock("entry")},
            metadata={
                "unresolved_required_source_values": ((7, "List", ()),),
            },
        ),
    })

    try:
        product_module._require_native_root_semantics(module, "root")
    except RuntimeError as error:
        assert "unlowered source values (7,)" in str(error)
    else:
        raise AssertionError("incomplete root was accepted for native emission")


def test_root_semantic_accounting_accepts_only_declared_workspace_and_projection():
    import src.compiler.project_compilation_product as product_module
    from src.transmogrifier.ssa import Function, SSAValue

    function = Function(
        "root",
        [
            SSAValue(1, dtype="int64", accounting={
                "compiler_frame_storage": "root",
            }),
            SSAValue(2, dtype="int64", accounting={
                "linked_call_frame_storage": "callee",
            }),
            SSAValue(3, dtype="int64"),
            SSAValue(4, dtype="int64"),
            SSAValue(5, dtype="int64", accounting={
                "exact_region_feed_source": ("root", 5, 0),
            }),
        ],
        {},
        metadata={
            "scalar_source_transforms": (
                (3, "items", "materialized_length"),
            ),
        },
    )

    assert product_module._unexplained_root_argument_ids(function) == (4,)


def test_unexplained_root_argument_details_persist_structural_use_sites():
    import src.compiler.project_compilation_product as product_module
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    escaped = SSAValue(4, dtype="int64")
    result = SSAValue(5, dtype="bool")
    function = Function(
        "root",
        [escaped],
        {"entry": BasicBlock("entry", [Instr(
            "Call", [escaped], result,
            attributes={
                "callee": "root__planned_region_2",
                "region_index": 2,
                "feed_ids": (4,),
            },
        )])},
    )

    assert product_module._unexplained_root_argument_details(function) == ({
        "value_id": 4,
        "dtype": "int64",
        "shape": [],
        "accounting": {},
        "uses": [{
            "block": "entry",
            "instruction_index": 0,
            "operation": "Call",
            "role": "arg:0",
            "callee": "root__planned_region_2",
            "region_index": 2,
        }],
    },)


def test_detached_region_projects_its_own_signature_and_instruction_receipts():
    import pickle
    from src.compiler import project_compilation_product as product_module
    from src.compiler.concordance_declarations import (
        COMPILE_ENTRY, COMPILE_POLICY, INGESTION, INGEST_SOURCE, POLICY_DECLARATION,
        REGION_SIGNATURE, RegionSignature, SSA_VALUE, SSAValueFact, SSAValueOrigin,
    )
    from src.compiler.identity_concordance import Mode, Novel, begin_identity_book, end_identity_book
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    book, token = begin_identity_book()
    try:
        scope = "builder@control:0"
        parent = Function("builder", [], {}, metadata={"tensor_shape_concordance_scope": scope})
        source = SSAValue(1, dtype="int64")
        output = SSAValue(2, dtype="int64")

        def post(page, row, fact):
            return book.post(page, row, fact, stage=INGESTION,
                             provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD)

        signature = post(REGION_SIGNATURE, (scope, 0), RegionSignature((1,), (2,)))
        policy = book.post(COMPILE_POLICY, ("operator_safety_arms",), "on", stage=COMPILE_ENTRY,
                           provenance=Novel(POLICY_DECLARATION, ()), mode=Mode.CONCORD)
        unused = post(REGION_SIGNATURE, (scope, 2), RegionSignature((), ()))
        for value in (source, output):
            post(SSA_VALUE, (scope, value.id),
                 SSAValueFact("int64", (), SSAValueOrigin.ADOPTED_GRAPH_ID))
        name = "builder__planned_region_0"
        region = Function(name, [source], {"entry": BasicBlock("entry", [
            Instr("FloorDiv", [source, source], output, attributes={
                "operator_safety_policy": policy, "operator_safety_arms": True,
            }),
            Instr("Ret", [output], None),
        ])}, metadata={
            "tensor_shape_concordance_scope": scope, "shape_scope": ("builder|shape", 0),
            "source_region_integral": {"owner": parent.name, "region_index": 0,
                                       "capture_value_ids": (1,), "output_value_ids": (2,)},
        })
        module = IRModule({parent.name: parent, name: region}, metadata={"identity_book": book})
        detached = product_module._source_region_module(module, name)
        projected = pickle.loads(pickle.dumps(detached)).metadata["identity_book"]
        assert projected.latest_ref(REGION_SIGNATURE, signature.row) == signature
        assert projected.latest_ref(COMPILE_POLICY, policy.row) == policy
        assert projected.latest_ref(REGION_SIGNATURE, unused.row) is None

        region.metadata["tensor_shape_concordance_scope"] = "other@control:0"
        assert "identity_book" not in product_module._source_region_module(module, name).metadata
        region.metadata["tensor_shape_concordance_scope"] = scope
        region.metadata["source_region_integral"]["output_value_ids"] = (3,)
        assert "identity_book" not in product_module._source_region_module(module, name).metadata
    finally:
        end_identity_book(token)


def test_source_region_accounting_accepts_only_a_complete_physical_abi():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    index = SSAValue(2, dtype="float64")
    zero = SSAValue(10, dtype="int")
    converted = SSAValue(32, dtype="int")
    predicate = SSAValue(33, dtype="bool")
    function = Function(
        "builder__planned_region_1",
        [index],
        {"entry": BasicBlock("entry", [
            Instr("Const", [], zero, {"value": 0}),
            Instr("Cast", [index], converted, {"target_dtype": "int"}),
            Instr("Ge", [converted, zero], predicate),
        ])},
        metadata={
            "source_region_integral": {
                "schema": "turing.source-region-integral.v1",
                "owner": "builder",
                "plan_name": "region_1",
                "region_index": 1,
                "closure_id": 4,
                "identity_token_chain": (
                    "source-region", "builder", "closure:4", "region_1",
                ),
            },
        },
    )
    module = IRModule({function.name: function})

    records = source_region_integral_accounting(
        module, {function.name: (predicate, zero, converted)},
    )

    assert len(records) == 1
    assert records[0]["complete"] is True
    assert records[0]["shortfalls"] == []
    assert records[0]["identity_token_chain"] == [
        "source-region", "builder", "closure:4", "region_1",
    ]


def test_source_region_accounting_accepts_concrete_opaque_reference_abi():
    from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue

    reference = SSAValue(2, dtype="opaque_ref")
    function = Function(
        "identity__planned_region_1",
        [reference],
        {"entry": BasicBlock("entry", [Instr("Ret", [reference], None)])},
        metadata={
            "source_region_integral": {
                "schema": "turing.source-region-integral.v1",
                "owner": "identity",
                "plan_name": "region_1",
                "region_index": 1,
                "closure_id": 4,
                "identity_token_chain": (
                    "source-region", "identity", "closure:4", "region_1",
                ),
            },
        },
    )

    record = source_region_integral_accounting(
        IRModule({function.name: function}), {function.name: (reference,)},
    )[0]

    assert record["complete"] is True
    assert record["shortfalls"] == []


def test_source_region_accounting_rejects_an_unranked_address_base():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    base = SSAValue(1, dtype="float64")
    index = SSAValue(2, dtype="int")
    address = SSAValue(3, dtype="int64")
    value = SSAValue(4, dtype="float64")
    function = Function(
        "builder__planned_region_2",
        [base, index],
        {"entry": BasicBlock("entry", [
            Instr("GetElementPtr", [base, index], address),
            Instr("Load", [address], value),
        ])},
        metadata={
            "source_region_integral": {
                "schema": "turing.source-region-integral.v1",
                "owner": "builder",
                "plan_name": "region_2",
                "region_index": 2,
                "closure_id": 5,
                "identity_token_chain": (
                    "source-region", "builder", "closure:5", "region_2",
                ),
            },
        },
    )

    record = source_region_integral_accounting(
        IRModule({function.name: function}), {function.name: (value,)},
    )[0]

    assert record["complete"] is False
    assert record["shortfalls"] == [{
        "kind": "unresolved-address-base-contracts",
        "value_ids": [1],
    }]


def test_source_region_accounting_accepts_an_exact_in_place_effect():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    base = SSAValue(1, dtype="float64", shape=(4,))
    index = SSAValue(2, dtype="int")
    value = SSAValue(3, dtype="float64")
    effect = SSAValue(4, dtype="float64", shape=(4,))
    function = Function(
        "builder__planned_region_2",
        [base, index, value],
        {"entry": BasicBlock("entry", [
            Instr("IndexedStore", [base, index, value], effect),
        ])},
        metadata={
            "source_region_integral": {
                "schema": "turing.source-region-integral.v1",
                "owner": "builder",
                "plan_name": "region_2",
                "region_index": 2,
                "closure_id": 5,
                "identity_token_chain": (
                    "source-region", "builder", "closure:5", "region_2",
                ),
                "capture_value_ids": (1, 2, 3),
                "output_value_ids": (),
                "effect_value_ids": (4,),
            },
        },
    )

    record = source_region_integral_accounting(
        IRModule({function.name: function}), {function.name: ()},
    )[0]

    assert record["complete"] is True
    assert record["effect_value_ids"] == [4]
    assert record["shortfalls"] == []


def test_source_region_accounting_follows_effect_through_address_lowering():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    base = SSAValue(1, dtype="float64", shape=(4,))
    index = SSAValue(2, dtype="int")
    value = SSAValue(3, dtype="float64")
    address = SSAValue(5, dtype="pointer")
    effect_attributes = {
        "lowered_from": "IndexedStore",
        "source_effect_value_id": 4,
    }
    function = Function(
        "builder__planned_region_2",
        [base, index, value],
        {"entry": BasicBlock("entry", [
            Instr(
                "GetElementPtr", [base, index], address,
                attributes=effect_attributes,
            ),
            Instr(
                "Store", [value, address], None,
                attributes=effect_attributes,
            ),
        ])},
        metadata={
            "source_region_integral": {
                "schema": "turing.source-region-integral.v1",
                "owner": "builder",
                "plan_name": "region_2",
                "region_index": 2,
                "closure_id": 5,
                "identity_token_chain": (
                    "source-region", "builder", "closure:5", "region_2",
                ),
                "capture_value_ids": (1, 2, 3),
                "output_value_ids": (),
                "effect_value_ids": (4,),
            },
        },
    )

    record = source_region_integral_accounting(
        IRModule({function.name: function}), {function.name: ()},
    )[0]

    assert record["complete"] is True
    assert record["effect_value_ids"] == [4]
    assert record["shortfalls"] == []


def test_source_region_accounting_rejects_scalarized_set_algebra():
    from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue

    left = SSAValue(1, dtype="float64", accounting={
        "sequence_id": 1,
        "program_abi_storage": "span",
        "program_abi_rank": 1,
    })
    right = SSAValue(2, dtype="float64", accounting={
        "sequence_id": 2,
        "program_abi_storage": "span",
        "program_abi_rank": 1,
    })
    result = SSAValue(3, dtype="float64")
    function = Function(
        "builder__planned_region_3",
        [left, right],
        {"entry": BasicBlock("entry", [
            Instr("BitOr", [left, right], result),
        ])},
        metadata={
            "source_region_integral": {
                "schema": "turing.source-region-integral.v1",
                "owner": "builder",
                "plan_name": "region_3",
                "region_index": 3,
                "closure_id": 6,
                "identity_token_chain": (
                    "source-region", "builder", "closure:6", "region_3",
                ),
            },
        },
    )

    record = source_region_integral_accounting(
        IRModule({function.name: function}), {function.name: (result,)},
    )[0]

    assert record["complete"] is False
    assert record["shortfalls"] == [{
        "kind": "unlowered-aggregate-operators",
        "occurrences": [{
            "operation": "BitOr",
            "argument_value_ids": [1, 2],
            "result_value_id": 3,
        }],
    }]


def test_structural_resident_table_verifier_proves_mutation_and_abi():
    from src.common.tensors.fused_ir import FusedProgram, OpStep
    from src.compiler.precompile_to_ssa import (
        lower_fused_integral_to_repository_ssa,
    )

    program = FusedProgram(
        version=1,
        feeds={13, 19, 289},
        steps=[OpStep(0, "IndexedStore", [289, 13, 19], {}, 290)],
        outputs={"mutated": 290},
        meta={},
        extras={
            "structural_resident_table_contract": {
                "schema": "turing.structural-resident-table-integral.v1",
                "sequences": [{
                    "sequence_id": 289,
                    "policy": "unique",
                    "column_count": 2,
                    "writable": True,
                    "column_dtypes": ["int64", "int64"],
                    "storage_identity": "Builder.external_values",
                    "value_record": "SSAValue",
                    "value_optional": True,
                }],
                "stores": [{
                    "effect_value_id": 290,
                    "key_value_id": 13,
                    "stored_value_id": 19,
                    "sequence_value_id": 289,
                }],
            },
        },
    )
    module, outputs, _exports, shortfalls = (
        lower_fused_integral_to_repository_ssa(
            program, function_name="restore_external_value",
        )
    )
    function = module.functions["restore_external_value"]
    function.metadata["subdivision_identity_token_chain"] = (
        "process-graph-subdivision", "Builder.lower", "region:6",
    )

    verification = verify_structural_resident_table_integral(
        module,
        outputs,
        "restore_external_value",
        repository_ssa_sha256="a" * 64,
    )

    assert shortfalls == ()
    assert verification["status"] == "verified"
    assert verification["probe_count"] == 3
    assert [probe["outcome"] for probe in verification["probes"]] == [
        "inserted", "updated", "capacity-exhausted",
    ]
    assert verification["abi"]["stored_record_identity"] == "SSAValue"


def test_project_discovery_includes_lexically_addressable_nested_functions():
    calls = discover_authored_calls("""
def first(value):
    def nested(item):
        return item
    return nested(value)

class Surface:
    def method(self, value):
        return value

    async def asynchronous(self):
        return 1
""")

    assert [(call.qualified_name, call.kind) for call in calls] == [
        ("Surface.asynchronous", "method"),
        ("Surface.method", "method"),
        ("first", "function"),
        ("first.<locals>.nested", "nested-function"),
    ]


def test_nested_function_partition_keeps_exact_lexical_shell_and_body():
    source = """import math

def outer(value):
    discarded = value * 1000
    def integral(item):
        return math.sin(item)
    return integral(value) + discarded

def unrelated(value):
    return value
"""

    partitioned, symbols = partition_authored_source(
        source, "outer.<locals>.integral",
    )

    assert "def outer(value):" in partitioned
    assert "discarded =" not in partitioned
    assert "def integral(item):" in partitioned
    assert "return math.sin(item)" in partitioned
    assert "return integral(value)" not in partitioned
    assert "def unrelated" not in partitioned
    assert symbols == ("integral", "math", "outer")
    ast.parse(partitioned)


def test_parent_call_depends_on_its_nested_authored_integral():
    source = """
def outer(value):
    def integral(item):
        return item + 1
    return integral(value)
"""

    assert dependency_ordered_authored_calls(source, ("outer",)) == (
        "outer.<locals>.integral", "outer",
    )


def test_authored_return_contract_does_not_borrow_nested_returns():
    source = """
def outer(flag):
    def child():
        return 3
    if flag:
        return child()
    return
"""

    assert authored_return_contract(source, "outer") == {
        "explicit_return_count": 2,
        "valued_return_count": 1,
        "requires_value_publication": True,
        "annotation": None,
    }


def test_authored_control_contract_excludes_children_and_counts_loop_exits():
    source = """
def encode(value):
    if value < 0:
        raise ValueError(value)
    while True:
        if value:
            value -= 1
        else:
            break
    def child():
        while True:
            continue
    return value
"""

    assert authored_control_contract(source, "encode") == {
        "if_count": 2,
        "raise_guard_count": 1,
        "loop_count": 1,
        "break_count": 1,
        "continue_count": 0,
        "loop_early_return_count": 0,
    }


def test_project_call_counts_the_native_compression_level_guard(tmp_path):
    from src.compiler.project_compilation_product import (
        _load_pickle_artifact, _native_validation_guard_count,
    )

    source = Path(__file__).resolve().parents[1] / "src/common/tensors/compression/octet_lz.py"
    receipt = compile_project_call(source, "_compression_effort", tmp_path)
    assert receipt["root_control_accounting"]["validation_count"] == 1
    assert receipt["repository_ssa_complete"]

    # A native exception in an unrelated arm cannot prove this guard.
    module, _outputs, exports = _load_pickle_artifact(tmp_path / "repository-ssa.pkl")
    function = module.functions[exports[0]]
    guarded_sites = {}
    authored_control_contract(
        source.read_text(encoding="utf-8"), "_compression_effort", guarded_raise_sites=guarded_sites,
    )
    wrong_site = {(("body", 0),): next(iter(guarded_sites.values()))}
    assert _native_validation_guard_count(module, function, wrong_site) == 0
    # Losing the fault edge also loses the receipt even with the exact Raise.
    fault, = [instruction for block in function.blocks.values() for instruction in block.instrs
              if instruction.op == "Trap" and instruction.attributes.get("fault_exit")]
    del fault.attributes["fault_exit"]
    assert _native_validation_guard_count(module, function, guarded_sites) == 0


def test_authored_control_contract_counts_return_that_terminates_a_loop():
    assert authored_control_contract(
        "def encode(value):\n"
        "    while True:\n"
        "        if value:\n"
        "            value -= 1\n"
        "        else:\n"
        "            return value\n",
        "encode",
    )["loop_early_return_count"] == 1


def test_bounded_failure_names_the_next_compilation_creep_action():
    records = [{
        "qualified_name": "outer",
        "status": "failed",
        "error_type": "ResourceLimitExceeded",
        "failure_stage": "planning complete control/operator graph",
    }]

    assert compilation_creep_frontier(
        records,
        {"outer": ("leaf", "outer.<locals>.integral")},
        {"outer": ("outer.<locals>.integral",)},
    ) == [{
        "qualified_name": "outer",
        "status": "failed",
        "action": "compile-deeper-authored-integrals",
        "authored_subunits": ["outer.<locals>.integral"],
        "resolved_process_graph_subunits": [],
        "dependencies": ["leaf", "outer.<locals>.integral"],
        "minimum_authored_integral": False,
        "failure_stage": "planning complete control/operator graph",
        "error_type": "ResourceLimitExceeded",
    }]


def test_incomplete_ssa_lowering_names_its_exact_compilation_frontier():
    error = SSALoweringIncompleteError((
        ("outer", SSALoweringShortfall(
            domain="control",
            name="sequence-mutation-guard",
            location="outer.body[2]",
            reason="mutation predicate is not exact",
        )),
        ("outer", SSALoweringShortfall(
            domain="control",
            name="sequence-mutation-guard",
            location="outer.body[7]",
            reason="mutation predicate is not exact",
        )),
        ("outer", SSALoweringShortfall(
            domain="operator",
            name="mapping-update",
            location="outer.body[9]",
            reason="fixed aggregate is absent",
        )),
    ))
    failure = {
        "qualified_name": "outer",
        "status": "failed",
        "error_type": type(error).__name__,
        "error": str(error),
        **error.to_failure_mapping(),
    }

    frontier, = compilation_creep_frontier([failure], {"outer": ()})

    assert frontier["action"] == "lower-unsupported-ssa-mechanics"
    assert frontier["frontier_kind"] == "ssa-lowering-incomplete"
    assert frontier["lowering_shortfall_count"] == 3
    assert frontier["lowering_shortfall_kinds"] == {
        "mapping-update": 1,
        "sequence-mutation-guard": 2,
    }


def test_bounded_failure_uses_resolved_process_graph_units_as_deeper_cut():
    frontier = compilation_creep_frontier([{
        "qualified_name": "outer",
        "status": "failed",
        "error_type": "ResourceLimitExceeded",
        "process_graph_subunits": ["stdlib.worker", "outer.helper"],
    }], {"outer": ()})

    assert frontier[0]["action"] == "compile-resolved-process-graph-units"
    assert frontier[0]["resolved_process_graph_subunits"] == [
        "outer.helper", "stdlib.worker",
    ]
    assert frontier[0]["minimum_authored_integral"] is False


def test_partial_return_failure_names_return_lowering_frontier():
    assert compilation_creep_frontier([{
        "qualified_name": "value",
        "status": "partial",
        "root_return_publication_complete": False,
    }], {"value": ()})[0]["action"] == "repair-root-return-lowering"


def test_partial_required_source_value_names_semantic_materialization_frontier():
    assert compilation_creep_frontier([{
        "qualified_name": "value",
        "status": "partial",
        "root_return_publication_complete": True,
        "unresolved_required_source_values": [[4, "input", []]],
    }], {"value": ()})[0]["action"] == (
        "materialize-required-source-values"
    )


def test_partial_link_failure_names_link_frame_frontier_before_extraction():
    frontier = compilation_creep_frontier([{
        "qualified_name": "value",
        "status": "partial",
        "root_return_publication_complete": True,
        "unmaterialized_extraction_boundaries": 0,
        "unresolved_call_count": 1,
    }], {"value": ("leaf",)})

    assert frontier[0]["action"] == "repair-linked-call-frame"


def test_compiler_graph_reference_leaf_names_table_abi_frontier_first():
    frontier = compilation_creep_frontier([{
        "qualified_name": "planner_phase",
        "status": "partial",
        "control_frontier_action": "repair-conditionals-control-lowering",
        "unresolved_program_abi_references": [{
            "parameter": "graph", "field": "G.nodes",
        }],
    }], {"planner_phase": ()})

    assert frontier[0]["action"] == "lower-compiler-graph-table-abi"


def test_compilation_creep_names_known_compiler_semantic_boundaries():
    cases = {
        "a static Python reference cannot be assigned through a runtime "
        "tensor index": "model-static-value-table-boundary",
        "blockers=('iterable-access=closure_aggregate',)":
            "model-resident-closure-aggregate",
        "generator consumer has no safe resident query lowering":
            "lower-generator-sequence-query",
        "resolved-schema-conflict": "repair-shared-sequence-schema",
        "cyclic loop-control containment":
            "repair-control-region-containment",
    }

    for error, expected in cases.items():
        frontier = compilation_creep_frontier([{
            "qualified_name": "phase",
            "status": "failed",
            "error_type": "ValueError",
            "error": error,
        }], {"phase": ()})
        assert frontier[0]["action"] == expected


def test_compilation_creep_names_stale_planned_node_keyerror():
    frontier = compilation_creep_frontier([{
        "qualified_name": "phase",
        "status": "failed",
        "error_type": "KeyError",
        "error": "56",
    }], {"phase": ()})

    assert frontier[0]["action"] == "repair-stale-planned-node-reference"


def test_call_filename_encoding_is_deterministic_reversible_in_spelling():
    assert encoded_call_name("Surface.method") == "Surface.method"
    assert encoded_call_name("operator<λ>") == "operator_u00003c__u0003bb__u00003e_"


def test_native_parameter_surface_uses_correlations_not_physical_order():
    from src.compiler.project_compilation_product import (
        _same_authored_parameter_surface,
    )

    assert _same_authored_parameter_surface(
        ("function_name", "body", "data"),
        ("function_name", "data", "body"),
    )
    assert not _same_authored_parameter_surface(
        ("function_name", "body", "data"),
        ("function_name", "data", "data"),
    )


def test_native_unit_name_is_target_safe_bounded_and_deterministic():
    identity = "Builder.method.<locals>.a_very_long_nested_compiler_integral"

    first = native_unit_name(identity)

    assert first == native_unit_name(identity)
    assert len(first) <= 63
    assert first.startswith("project_unit__")
    assert "." not in first


def test_worker_resident_memory_can_be_measured():
    import os

    measured = resident_bytes(os.getpid())
    assert measured is not None
    assert measured > 0


def test_source_partition_retains_exact_dependency_closure_and_line_numbers():
    source = """from __future__ import annotations
import json
import pathlib

UNUSED = 41
USED = 7

def leaf(value):
    return json.dumps(value + USED)

def root(value):
    return leaf(value)

def unrelated(value):
    return pathlib.Path(value)
"""

    partitioned, symbols = partition_authored_source(source, "root")

    assert symbols == ("USED", "annotations", "json", "leaf", "root")
    assert "import pathlib" not in partitioned
    assert "UNUSED = 41" not in partitioned
    assert "def unrelated" not in partitioned
    assert "def root" in partitioned
    assert ast.parse(partitioned).body[-1].lineno == 11


def test_worker_receipts_link_in_dependency_order(tmp_path):
    records = [
        {"qualified_name": "root", "status": "complete", "path": "root"},
        {"qualified_name": "leaf", "status": "complete", "path": "leaf"},
    ]
    plans = {
        "root": {
            "units": [
                {"qualified_names": ["leaf"], "dependency_units": []},
                {"qualified_names": ["root"], "dependency_units": [0]},
            ],
        },
        "leaf": {
            "units": [
                {"qualified_names": ["leaf"], "dependency_units": []},
            ],
        },
    }
    for name, plan in plans.items():
        directory = tmp_path / name
        directory.mkdir()
        (directory / "unit.json").write_text(json.dumps({
            "compilation_unit_plan": plan,
        }), encoding="utf-8")

    ordered = dependency_ordered_records(tmp_path, records)

    assert [record["qualified_name"] for record in ordered] == ["leaf", "root"]


def test_source_calls_launch_dependencies_before_callers():
    source = """
def root(value):
    return middle(value)

def leaf(value):
    return value

def middle(value):
    return leaf(value)
"""

    assert dependency_ordered_authored_calls(
        source, ("root", "middle", "leaf"),
    ) == ("leaf", "middle", "root")


def test_requested_root_expands_and_orders_its_authored_dependency_closure():
    source = """
def root(value):
    return middle(value)

def leaf(value):
    return value

def middle(value):
    return leaf(value)
"""

    assert dependency_ordered_authored_calls(source, ("root",)) == (
        "leaf", "middle", "root",
    )


def test_dependency_closure_follows_constructed_object_methods():
    source = """
class Builder:
    def __init__(self, value):
        self.value = value

    def lower(self):
        return self.finish()

    def finish(self):
        return self.value

def compile_phase(value):
    builder = Builder(value)
    builder.lower()
    return builder.finish()
"""

    ordered = dependency_ordered_authored_calls(source, ("compile_phase",))

    assert set(ordered) == {
        "Builder.__init__", "Builder.lower", "Builder.finish", "compile_phase",
    }
    assert ordered.index("Builder.finish") < ordered.index("Builder.lower")
    assert ordered[-1] == "compile_phase"


def test_dependency_closure_follows_annotated_parameter_methods():
    source = """
class Builder:
    def finish(self):
        return 1

def compile_phase(builder: Builder):
    return builder.finish()
"""

    assert dependency_ordered_authored_calls(source, ("compile_phase",)) == (
        "Builder.finish", "compile_phase",
    )


def test_linked_dependency_retains_authored_definition_as_call_frame_contract():
    source = """
def leaf(value):
    return value + 1

def root(value):
    return leaf(value)
"""

    partitioned, symbols = partition_authored_source(
        source, "root", linked_dependencies=("leaf",),
    )

    assert "def leaf" in partitioned
    assert "def root" in partitioned
    assert "return leaf(value)" in partitioned
    assert symbols == ("leaf", "root")
    assert "def leaf" in source


def test_method_partition_keeps_class_shell_and_selected_method_only():
    source = """
class Builder:
    category = "compiler"

    def first(self, value):
        return value + 1

    def second(self, value):
        return value * 2
"""

    partitioned, symbols = partition_authored_source(
        source, "Builder.second",
    )

    assert "class Builder:" in partitioned
    assert 'category = "compiler"' in partitioned
    assert "def first" not in partitioned
    assert "def second" in partitioned
    assert "Builder.second" in {
        call.qualified_name for call in discover_authored_calls(partitioned)
    }
    assert symbols == ("Builder", "category", "second")


def test_constructor_partition_pursues_its_authored_dependencies():
    source = """
class Geometry:
    pass

class Algorithm:
    def __init__(self):
        self.geometry = Geometry()
"""
    partitioned, _ = partition_authored_source(source, "Algorithm.__init__")
    assert "class Geometry:" in partitioned
    assert "self.geometry = Geometry()" in partitioned


def test_link_product_loads_the_selected_repository_ssa_unit(tmp_path):
    artifact = tmp_path / "units" / "leaf" / "repository-ssa.pkl"
    artifact.parent.mkdir(parents=True)
    with artifact.open("wb") as stream:
        pickle.dump(("module", "outputs", "exports"), stream)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "schema": "turing.project-compilation-product.v1",
    }), encoding="utf-8")
    (tmp_path / "links.json").write_text(json.dumps({
        "schema": "turing.project-compilation-links.v1",
        "links": [{
            "qualified_name": "leaf",
            "artifact": "units/leaf/repository-ssa.pkl",
            "exports": ["leaf"],
        }],
    }), encoding="utf-8")

    product = open_project_compilation_product(tmp_path)

    assert product.load_repository_ssa("leaf") == (
        "module", "outputs", "exports",
    )


def test_variadic_bytes_probes_keep_argument_order_and_fixed_defaults(monkeypatch):
    from src.compiler import project_compilation_product as projects

    def packet(prefix: bytes, /, flag=7, *values: int, suffix=b"!"):
        return prefix + bytes((flag, *values)) + suffix

    def check(product, cases, *, _verified_callables):
        specification = cases["packet"]
        probes = specification["probes"]
        assert probes[0] == (b"", 7)
        assert [p[2:] for p in probes] == [(), (1,), (0, 127, 128, 5)]
        assert all(p[1] == 7 for p in probes)
        assert specification["expected_probe_results"] == [packet(*p) for p in probes]
        _verified_callables["packet"] = packet
        return ({"verified": True, "replay_status": "available"},)

    monkeypatch.setattr(projects, "verify_project_product_cases", check)
    deployed = projects._verify_bytes_product_automatically(
        None, "packet", packet, variadic_span={"parameter": "values", "sequence_id": 1},
    )
    assert deployed is packet
    with pytest.raises(ValueError, match="no matching authored positional collector"):
        projects._verify_bytes_product_automatically(
            None, "packet", packet, variadic_span={"parameter": "flag", "sequence_id": 1},
        )


def test_undeclared_variadic_input_never_activates_automatic_bytes_probes():
    from src.compiler import project_compilation_product as projects

    def packet(*values):
        pytest.fail("missing native span must refuse before evaluating probes")

    with pytest.raises(ValueError, match="published positional span"):
        projects._verify_bytes_product_automatically(None, "packet", packet)


def test_automatic_bytes_surface_uses_replayable_sequence_cases(tmp_path, monkeypatch):
    from src.compiler import project_compilation_product as projects

    def packet(data: bytes, prefix: bytes = b"", *, level=1):
        return prefix + data + bytes([level])

    product = SimpleNamespace(root=tmp_path, links={"packet": {
        "source_module": "packet_module", "native_api": "api.yaml",
        "native_entrypoint": "native_packet",
    }})
    monkeypatch.setattr(projects, "_resolve_product_callable", lambda *_: (None, packet))
    monkeypatch.setattr("src.compiler.compiled_program_api.load_api", lambda _: {
        "entry_points": [{"name": "native_packet"}],
        "metadata": {"sequence_output_surfaces": {"native_packet": [
            {"materialization_identity": "builtins.bytes"},
        ]}},
    })
    deployed = object()

    def check_cases(received, cases, *, _verified_callables):
        assert received is product
        specification = cases["packet"]
        probes = specification["probes"]
        assert probes[0] == {"data": b"", "prefix": b""}
        assert probes[1]["data"] != probes[1]["prefix"]
        assert 255 in probes[1]["data"]
        assert probes[2]["data"][:5] == probes[2]["data"][5:10]
        assert specification["expected_probe_results"] == [
            probe["prefix"] + probe["data"] + bytes([1]) for probe in probes
        ]
        _verified_callables["packet"] = deployed
        return ({"verified": True, "replay_status": "available"},)

    monkeypatch.setattr(projects, "verify_project_product_cases", check_cases)
    assert projects.verify_project_unit_automatically(product, "packet") is deployed

    monkeypatch.setattr(projects, "verify_project_product_cases", lambda *a, **kw: (
        {"verified": False, "reason": "missing runtime binding"},))
    with pytest.raises(ValueError, match="missing runtime binding"):
        projects.verify_project_unit_automatically(product, "packet")


def test_automatic_scalar_verification_is_abi_selected(
    tmp_path, monkeypatch,
):
    owner = SimpleNamespace()

    def leaf(value):
        return value + 1

    owner.leaf = leaf
    observed = {}

    class Product:
        root = tmp_path
        manifest = {"source": (tmp_path / "source.py").as_posix()}
        links = {
            "leaf": {
                "source_module": "compiler_leaf_module",
                "native_api": "leaf.api.yaml",
                "native_entrypoint": "leaf_native",
            },
        }

        def verify_native_scalar_callable(
            self, qualified_name, authored, probes, *, activation_adapter=None,
            ignored_source_parameters=(), probe_factory=None,
            native_result_codec=None,
            expected_probe_results=None,
        ):
            observed.update({
                "qualified_name": qualified_name,
                "authored": authored,
                "probes": tuple(probes),
                "activation_adapter": activation_adapter,
                "ignored_source_parameters": tuple(ignored_source_parameters),
                "probe_factory": probe_factory,
                "native_result_codec": native_result_codec,
                "expected_probe_results": tuple(expected_probe_results or ()),
            })

            def deployed(value):
                return value + 1

            deployed.__turing_native_verification__ = {
                "probe_count": 3,
                "native_probe_count": 3,
                "fallback_probe_count": 0,
            }
            return deployed

    (tmp_path / "leaf.api.yaml").write_text("api", encoding="utf-8")
    (tmp_path / "source.py").write_text(
        "def leaf(value):\n    return value + 1\n", encoding="utf-8",
    )
    monkeypatch.setattr(
        "src.compiler.project_compilation_product."
        "open_project_compilation_product",
        lambda _path: Product(),
    )
    monkeypatch.setattr(
        "src.compiler.project_compilation_product._resolve_product_callable",
        lambda _module, _name: (owner, leaf),
    )
    monkeypatch.setattr(
        "src.compiler.compiled_program_api.load_api",
        lambda _path: {"entry_points": [{
            "name": "leaf_native",
            "parameters": [
                {
                    "name": "value", "source_name": "value",
                    "role": "input", "ctypes": "c_int64",
                },
                {"name": "result", "role": "output", "ctypes": "c_int64"},
            ],
        }]},
    )

    result, = verify_project_scalar_units_automatically(tmp_path)

    assert result["status"] == "verified"
    assert observed["authored"] is leaf
    assert observed["probes"] == (
        {"value": -3}, {"value": 1}, {"value": 5},
    )
    assert observed["activation_adapter"] == "descriptor-call-v1"
    assert observed["ignored_source_parameters"] == ()
    assert observed["probe_factory"] == "authored-contract-scalar-v1"
    assert observed["native_result_codec"] is None
    assert observed["expected_probe_results"] == (-2, 2, 6)


def test_automatic_scalar_verification_proves_unused_method_receiver(
    tmp_path, monkeypatch,
):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        "class Target:\n"
        "    def available(self):\n"
        "        return True\n",
        encoding="utf-8",
    )

    class Target:
        def available(self):
            return True

    observed = {}

    class Product:
        root = tmp_path
        manifest = {"source": source_path.as_posix()}
        links = {"Target.available": {
            "source_module": "compiler_target_module",
            "native_api": "available.api.yaml",
            "native_entrypoint": "Target_available",
        }}

        def verify_native_scalar_callable(self, name, authored, probes, **kwargs):
            observed.update({
                "name": name,
                "authored": authored,
                "probes": tuple(probes),
                **kwargs,
            })

            def deployed(_self):
                return True

            deployed.__turing_native_verification__ = {
                "probe_count": 3,
                "native_probe_count": 3,
                "fallback_probe_count": 0,
            }
            return deployed

    (tmp_path / "available.api.yaml").write_text("api", encoding="utf-8")
    monkeypatch.setattr(
        "src.compiler.project_compilation_product."
        "open_project_compilation_product",
        lambda _path: Product(),
    )
    monkeypatch.setattr(
        "src.compiler.project_compilation_product._resolve_product_callable",
        lambda _module, _name: (Target, Target.available),
    )
    monkeypatch.setattr(
        "src.compiler.compiled_program_api.load_api",
        lambda _path: {"entry_points": [{
            "name": "Target_available",
            "parameters": [{
                "name": "result", "role": "output", "ctypes": "c_bool",
            }],
        }]},
    )

    result, = verify_project_scalar_units_automatically(tmp_path)

    assert result["status"] == "verified"
    assert observed["ignored_source_parameters"] == ("self",)
    assert observed["probes"] == (
        {"self": None}, {"self": None}, {"self": None},
    )


def test_scalar_verifier_executes_with_ast_proven_ignored_receiver(
    tmp_path, monkeypatch,
):
    import ctypes
    from src.compiler.project_compilation_product import ProjectCompilationProduct

    source = "class Target:\n    def available(self):\n        return True\n"
    source_path = tmp_path / "source.py"
    source_path.write_text(source, encoding="utf-8")
    native_root = tmp_path / "units" / "available" / "native"
    native_root.mkdir(parents=True)
    api_path = native_root / "available.api.yaml"
    library_path = native_root / "available.dll"
    api_path.write_text("api", encoding="utf-8")
    library_path.write_bytes(b"native")

    product = ProjectCompilationProduct(
        root=tmp_path,
        manifest={
            "source": source_path.as_posix(),
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        },
        links={"Target.available": {
            "native_api": api_path.relative_to(tmp_path).as_posix(),
            "native_library": library_path.relative_to(tmp_path).as_posix(),
            "native_entrypoint": "Target_available",
        }},
    )

    def authored(self):
        return True

    def native(output):
        output._obj.value = True

    fake_library = SimpleNamespace(Target_available=native)
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: fake_library)
    monkeypatch.setattr(
        "src.compiler.compiled_program_api.load_api",
        lambda _path: {"entry_points": [{
            "name": "Target_available",
            "symbol": "Target_available",
            "parameters": [{
                "name": "result", "role": "output", "ctypes": "c_bool",
            }],
        }]},
    )

    deployed = product.verify_native_scalar_callable(
        "Target.available",
        authored,
        ({"self": None}, {"self": None}, {"self": None}),
        ignored_source_parameters=("self",),
        activation_adapter="descriptor-call-v1",
        probe_factory="authored-contract-scalar-v1",
    )

    assert deployed(object()) is True
    assert deployed.__turing_native_verification__["ignored_source_parameters"] == [
        "self"
    ]


def test_scalar_verifier_decodes_an_unsigned_word_from_signed_native_abi(
    tmp_path, monkeypatch,
):
    import ctypes
    from src.compiler.project_compilation_product import ProjectCompilationProduct

    source = "def word():\n    return 0xFFFFFFFFFFFFFFFF\n"
    source_path = tmp_path / "source.py"
    source_path.write_text(source, encoding="utf-8")
    native_root = tmp_path / "units" / "word" / "native"
    native_root.mkdir(parents=True)
    api_path = native_root / "word.api.yaml"
    library_path = native_root / "word.dll"
    api_path.write_text("api", encoding="utf-8")
    library_path.write_bytes(b"native")
    product = ProjectCompilationProduct(
        root=tmp_path,
        manifest={
            "source": source_path.as_posix(),
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        },
        links={"word": {
            "native_api": api_path.relative_to(tmp_path).as_posix(),
            "native_library": library_path.relative_to(tmp_path).as_posix(),
            "native_entrypoint": "word",
        }},
    )

    def authored():
        return 0xFFFFFFFFFFFFFFFF

    def native(output):
        output._obj.value = -1

    monkeypatch.setattr(
        ctypes, "CDLL", lambda _path: SimpleNamespace(word=native),
    )
    monkeypatch.setattr(
        "src.compiler.compiled_program_api.load_api",
        lambda _path: {"entry_points": [{
            "name": "word", "symbol": "word",
            "parameters": [{
                "name": "result", "role": "output", "ctypes": "c_int64",
            }],
        }]},
    )

    deployed = product.verify_native_scalar_callable(
        "word", authored, ((),),
        native_result_codec="unsigned-c_int64-v1",
    )

    assert deployed() == 0xFFFFFFFFFFFFFFFF
    assert deployed.__turing_native_verification__["native_result_codec"] == (
        "unsigned-c_int64-v1"
    )


def _verified_install_fixture(tmp_path):
    source_path = tmp_path / "authored_module.py"
    source = "def leaf(value):\n    return ('source', value)\n"
    source_path.write_text(source, encoding="utf-8")
    namespace = {}
    exec(compile(source, str(source_path), "exec"), namespace)
    owner = SimpleNamespace(leaf=namespace["leaf"])
    api_path = tmp_path / "units" / "leaf" / "native" / "leaf.api.yaml"
    library_path = api_path.with_name("leaf.dll")
    api_path.parent.mkdir(parents=True)
    api_path.write_bytes(b"api")
    library_path.write_bytes(b"library")
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    verification = {
        "schema": "turing.native-callable-verification.v1",
        "qualified_name": "leaf",
        "abi_kind": "sequence",
        "source_sha256": source_hash,
        "api_sha256": hashlib.sha256(api_path.read_bytes()).hexdigest(),
        "library_sha256": hashlib.sha256(library_path.read_bytes()).hexdigest(),
        "probe_count": 2,
        "native_probe_count": 2,
        "fallback_probe_count": 0,
        "status": "verified",
    }
    (library_path.parent / "native-verification.json").write_text(
        json.dumps(verification), encoding="utf-8",
    )
    deployed = lambda value: ("native", value)
    deployed.__turing_native_verification__ = verification
    (tmp_path / "manifest.json").write_text(json.dumps({
        "schema": "turing.project-compilation-product.v1",
        "source": str(source_path),
        "source_sha256": source_hash,
    }), encoding="utf-8")
    (tmp_path / "links.json").write_text(json.dumps({
        "schema": "turing.project-compilation-links.v1",
        "links": [{
            "qualified_name": "leaf",
            "artifact": "units/leaf/repository-ssa.pkl",
            "native_api": "units/leaf/native/leaf.api.yaml",
            "native_library": "units/leaf/native/leaf.dll",
            "native_entrypoint": "leaf",
        }],
    }), encoding="utf-8")
    return open_project_compilation_product(tmp_path), owner, deployed, source_path


def test_verified_install_uses_native_and_preserves_authored_source(tmp_path):
    from src.common.tensors.source_realization import authored_source_realization

    product, owner, deployed, _ = _verified_install_fixture(tmp_path)
    product.install_callable("leaf", owner, deployed)

    assert owner.leaf(3) == ("native", 3)
    with authored_source_realization():
        assert owner.leaf(3) == ("source", 3)


def test_verified_install_preserves_property_descriptor_and_source(tmp_path):
    from src.common.tensors.source_realization import authored_source_realization

    product, _owner, deployed, _ = _verified_install_fixture(tmp_path)

    class Owner:
        @property
        def leaf(self):
            return ("source", 3)

    # The fixture's source revision proof is intentionally about its authored
    # module, so give this local getter that exact source callable while testing
    # descriptor preservation independently.
    descriptor = Owner.__dict__["leaf"]
    descriptor.fget.__turing_authored_source_callable__ = _owner.leaf
    native = lambda self: ("native", 3)
    native.__turing_native_verification__ = (
        deployed.__turing_native_verification__
    )
    product.install_callable("leaf", Owner, native)

    assert isinstance(Owner.__dict__["leaf"], property)
    instance = Owner()
    assert instance.leaf == ("native", 3)
    with authored_source_realization():
        assert instance.leaf == ("source", instance)


def test_verified_install_rejects_changed_authored_source(tmp_path):
    product, owner, deployed, source_path = _verified_install_fixture(tmp_path)
    source_path.write_text(
        "def leaf(value):\n    return ('changed', value)\n", encoding="utf-8",
    )

    try:
        product.install_callable("leaf", owner, deployed)
    except ValueError as error:
        assert "changed after compilation" in str(error)
    else:
        raise AssertionError("stale native deployment was installed")


def test_verified_install_rejects_changed_native_library(tmp_path):
    product, owner, deployed, _ = _verified_install_fixture(tmp_path)
    (tmp_path / "units" / "leaf" / "native" / "leaf.dll").write_bytes(
        b"tampered",
    )

    try:
        product.install_callable("leaf", owner, deployed)
    except ValueError as error:
        assert "changed after verification" in str(error)
    else:
        raise AssertionError("tampered native deployment was installed")


def test_verified_install_rejects_scalar_record_probe_fallback(tmp_path):
    product, owner, deployed, _ = _verified_install_fixture(tmp_path)
    deployed.__turing_native_verification__ = {
        **deployed.__turing_native_verification__,
        "abi_kind": "scalar-record",
        "native_probe_count": 1,
        "fallback_probe_count": 1,
    }

    try:
        product.install_callable("leaf", owner, deployed)
    except ValueError as error:
        assert "did not prove every probe" in str(error)
    else:
        raise AssertionError("fallback-dependent record deployment was installed")


def test_verified_install_accepts_accounted_record_return_fallback(tmp_path):
    product, owner, deployed, _ = _verified_install_fixture(tmp_path)
    verification = {
        **deployed.__turing_native_verification__,
        "abi_kind": "record-return",
        "native_probe_count": 1,
        "fallback_probe_count": 1,
    }
    deployed.__turing_native_verification__ = verification
    receipt = tmp_path / "units" / "leaf" / "native" / "native-verification.json"
    receipt.write_text(json.dumps(verification), encoding="utf-8")

    product.install_callable("leaf", owner, deployed)

    assert owner.leaf(3) == ("native", 3)


def test_verified_install_rejects_record_return_without_native_probe(tmp_path):
    product, owner, deployed, _ = _verified_install_fixture(tmp_path)
    verification = {
        **deployed.__turing_native_verification__,
        "abi_kind": "record-return",
        "native_probe_count": 0,
        "fallback_probe_count": 2,
    }
    deployed.__turing_native_verification__ = verification

    try:
        product.install_callable("leaf", owner, deployed)
    except ValueError as error:
        assert "record-return probe" in str(error)
    else:
        raise AssertionError("fallback-only record deployment was installed")


def test_finished_ssa_artifact_releases_unpickleable_frontend_graphs():
    import ast as live_module

    table = FunctionTable()
    reference = table.declare("leaf", qualified_name="package.leaf")
    entry = table.resolve_graph(reference, object())
    entry.python_callable = lambda value: value
    entry.implementations["python"] = entry.python_callable
    entry.metadata.update({"source_node": 17, "live_module": live_module})
    module = IRModule({}, function_table=table)

    detach_repository_ssa_frontend(module)

    assert entry.reference.address == reference.address
    assert entry.qualified_name == "package.leaf"
    assert entry.graph is None
    assert entry.python_callable is None
    assert entry.implementations == {}
    assert entry.metadata == {
        "source_node": 17,
        "function_address_identity": "package.leaf",
    }
    pickle.dumps(module)


def test_source_acceptance_projects_return_site_rows_of_the_read_scope():
    """The reducer's return-site rows are keyed by the site's node cell and
    are successors of the graph's cells, so the predecessor projection never
    carried them: a worker then held no record to stamp its return edges
    against and the composed-SSA audit refused every early return of a
    record-returning function (``return-site-edge-disagreement``, observed
    on ``prefixed_lower_hex_integer_glyph_tokens``).  They are rooted like
    the lexical binding rows."""
    import networkx as nx

    from src.compiler.concordance_declarations import (
        INGESTION,
        INGESTION_VALUE,
        INGEST_SOURCE,
        REDUCER_RETURN,
        RETURN_SITE_CONTAINER,
        RETURN_SITE_SLOT,
        ContainerKind,
        NodeFact,
    )
    from src.compiler.identity_concordance import (
        Derived,
        IdentityBook,
        Mode,
        Novel,
    )

    scope = ("lexical_reads:compiler_probe.returner", 0)
    ingestion_scope = ("ingestion:returner", 0)
    book = IdentityBook()
    site = book.post(
        INGESTION_VALUE, (ingestion_scope, 7),
        NodeFact("Name", "result", "value"), stage=INGESTION,
        provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD,
    )
    value = book.post(
        INGESTION_VALUE, (ingestion_scope, 1),
        NodeFact("List", "result", "value"), stage=INGESTION,
        provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD,
    )
    slot = book.post(
        RETURN_SITE_SLOT, (scope, site, 0), value, stage=REDUCER_RETURN,
        provenance=Derived((value, site)), mode=Mode.CONCORD,
    )
    container = book.post(
        RETURN_SITE_CONTAINER, (scope, site), ContainerKind.VALUE,
        stage=REDUCER_RETURN, provenance=Derived((site,)), mode=Mode.CONCORD,
    )
    body_graph = nx.DiGraph()
    body_graph.graph.update({
        "lexical_read_scope": scope,
        "function_name": "returner",
        "return_site_spans": {site: (4, 11, 4, 17)},
        "return_slot_values": {(4, 11, 4, 17): (1,)},
    })
    body_graph.add_node(1, type="List", value_id=1, source_cell=value)
    body = SimpleNamespace(G=body_graph)
    table = SimpleNamespace(entry=lambda _reference: SimpleNamespace(
        graph=body,
        qualified_name="compiler_probe.returner",
    ))
    graph = SimpleNamespace(function_table=table, G=SimpleNamespace(graph={}))

    projected = project_process_graph_acceptance(graph, (0,), book=book)

    assert projected.page(RETURN_SITE_SLOT.name).latest((scope, site, 0)) == value
    assert projected.page(RETURN_SITE_CONTAINER.name).latest((scope, site)) == ContainerKind.VALUE
    assert projected.stamp_of(slot) == book.stamp_of(slot)
    assert projected.stamp_of(container) == book.stamp_of(container)
    assert projected.stamp_of(site) == book.stamp_of(site)


STRUCTURAL_RETURN_SOURCE = '''
def excludes(value: int) -> bool:
    return value < 0


def reaches(value: int) -> bool:
    if excludes(value):
        return False
    return not value > 7 or value == 9
'''


def test_recovered_structural_values_are_ssa_value_rows_of_their_function(tmp_path):
    """The fall-through ``return not ... or ...`` of ``reaches`` is lowered
    structurally; the native function answers like Python, bool for bool."""
    import numpy as np
    from src.compiler.ssa_c_backend import emit_ssa_to_c

    namespace = {}
    exec(STRUCTURAL_RETURN_SOURCE, namespace)
    module, _outputs, exports = lower_ast_source_to_ssa(
        STRUCTURAL_RETURN_SOURCE, "reaches", name="structural_reaches",
        extraction_contract="extraction_contracts/program_extraction.yaml",
        progress=lambda message: None,
    )
    root = module.functions[exports[0]]
    parameters = dict(root.metadata["parameter_names"])
    (returned,) = [
        instruction.args for block in root.blocks.values()
        for instruction in block.instrs if instruction.op == "Ret"
    ]
    artifact = emit_ssa_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "native", optimization="O0")
    for value in range(-3, 13):
        expected = namespace["reaches"](value)
        execution = artifact.prepare_execution(
            {parameters["value"]: np.array([value])}
        ).run()
        (got,) = [np.asarray(execution.buffers[v.id]) for v in returned]
        assert got.reshape(-1).tolist() == [expected], (value, got, expected)
        assert got.dtype.kind == "b", (value, got.dtype)


def test_repository_llvm_outputs_read_typed_buffers_in_source_return_order(tmp_path):
    import numpy as np

    from src.compiler.project_compilation_product import (
        _dump_pickle_artifact,
        _load_native_unit_interface,
        _publish_native_unit_interface,
        invoke_repository_llvm_outputs,
    )
    from src.compiler.ssa_llvm_backend import compile_artifact, emit_ssa_function_to_llvm
    from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue

    matrix = SSAValue(0, "float64", (2, 3))
    count = SSAValue(1, "int64", ())
    doubled_matrix = SSAValue(2, "float64", (2, 3))
    doubled_count = SSAValue(3, "int64", ())
    function = Function("heterogeneous_return", [matrix, count], {
        "entry": BasicBlock("entry", [
            Instr("Br", [], None, attributes={"target": "work"}),
        ], ["work"]),
        "work": BasicBlock("work", [
            Instr("Add", [matrix, matrix], doubled_matrix),
            Instr("Add", [count, count], doubled_count),
            Instr("Ret", [doubled_matrix, doubled_count], None),
        ]),
    })
    function.metadata["native_output_paths"] = (((1,), 2), ((0,), 3))
    function.metadata["native_return_container_kind"] = "tuple"
    module = IRModule({function.name: function})
    outputs = {function.name: (doubled_matrix, doubled_count)}
    exports = (function.name,)
    _dump_pickle_artifact(tmp_path / "repository-ssa.pkl", (module, outputs, exports))
    receipt = _publish_native_unit_interface(module, outputs, exports, tmp_path, unit_index=0)
    header, _outputs, _exports = _load_native_unit_interface(tmp_path / receipt["artifact"])
    signature = header.functions[function.name].metadata["native_interface"]
    wrapper = emit_ssa_function_to_llvm(
        header, function.name, entry_name="heterogeneous_return_wrapper",
    )
    artifact = compile_artifact(wrapper, directory=tmp_path / "wrapper")

    feeds = {
        0: np.arange(6, dtype=np.float64).reshape(2, 3),
        1: np.int64((1 << 54) + 1),
    }

    observed_count, observed_matrix = invoke_repository_llvm_outputs(
        artifact, signature, feeds,
    )
    np.testing.assert_array_equal(observed_count, feeds[1] + feeds[1], strict=True)
    np.testing.assert_array_equal(observed_matrix, feeds[0] + feeds[0], strict=True)

    with pytest.raises(ValueError, match="native feed 0 has float32"):
        invoke_repository_llvm_outputs(
            artifact, signature, {**feeds, 0: feeds[0].astype(np.float32)},
        )
    with pytest.raises(ValueError, match="native feed 0 has float64"):
        invoke_repository_llvm_outputs(
            artifact, signature, {**feeds, 0: feeds[0].reshape(3, 2)},
        )
