"""Imported annotation records use the ordinary declaration/identity path."""
import ast
import importlib.util
import sys
from types import SimpleNamespace
import pytest
from src.compiler.identity_concordance import begin_identity_book, end_identity_book, CorrelationTable, Derived, Mode
from src.compiler.concordance_declarations import (
    CLASS_DECLARATION, CLASS_FIELD_DECLARATION, PARAMETER_ANNOTATION,
    FUNCTION_RETURN_ANNOTATION, SOURCE_RECORD_VIEW_SCHEMA,
    SOURCE_FIELD_UNRESOLVED, STATIC_SYMBOL_DEFINITION, INGESTION,
)
from src.transmogrifier.graph import graph_express2
from src.transmogrifier.graph.graph_express2 import (
    _source_ast_definition, _annotate_visual_source_owners,
    _source_owner_annotation_declaration_shells,
)


def _module(tmp_path, monkeypatch, name):
    path = tmp_path / (name + ".py")
    path.write_text("""from __future__ import annotations
class Record:
    optional_value: int | None = None
    def unused(self):
        raise RuntimeError('not executable source')
class Factory:
    @classmethod
    def result(cls) -> "Record":
        return Record()
class Mutable:
    def __init__(self):
        self.value = 0.0
    def update(self):
        self.value = Factory.result()
def read(record: "Record"):
    return record.optional_value
def result() -> "Record":
    return None
def scalar(value: int, flag: bool, values: list[float]) -> float:
    return float(value)
""")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _admit(module, function, identities):
    target = getattr(module, function)
    definition = _source_ast_definition(target)
    definition._python_source_identity = (module.__name__, target.__qualname__)
    _annotate_visual_source_owners(definition, module_name=module.__name__)
    return _source_owner_annotation_declaration_shells(
        target, source_definition=definition, record_identities=identities,
    )


def test_literal_field_writer_settles_constructor_identity_without_pursuing_other_writers(tmp_path, monkeypatch):
    module = _module(tmp_path, monkeypatch, "scalar_field_writer")
    book, token = begin_identity_book()
    try:
        def unexpected(*args, **kwargs):
            pytest.fail("Other writers of a field with a literal scalar assignment need no recovery")

        monkeypatch.setattr(graph_express2, "_ast_local_constructor_bindings", unexpected)
        assert graph_express2._class_field_reference(module.Mutable, "value", frozenset()) is None
        receipt = book.latest_ref(SOURCE_FIELD_UNRESOLVED, ("scalar_field_writer.Mutable", "value"))
        assert receipt is not None
        (writer, _stage), = book.edges_into(receipt)
        assert writer.row[:2] == ("scalar_field_writer", "Mutable.__init__")
        monkeypatch.setattr(graph_express2, "_source_ast_definition", unexpected)
        assert graph_express2._class_field_reference(module.Mutable, "value", frozenset()) is None
    finally:
        end_identity_book(token)


def test_quoted_parameter_and_return_keep_exact_callable_class_field_causes(tmp_path, monkeypatch):
    module = _module(tmp_path, monkeypatch, "annotation_import_left")
    book, token = begin_identity_book()
    try:
        identity = module.Record.__module__ + "." + module.Record.__qualname__
        shells = _admit(module, "read", (identity,))
        assert len(shells) == 1
        assert shells[0].name == "Record"
        assert shells[0]._turing_declaration_fragment is True
        assert shells[0]._python_source_identity == (
            module.__name__, module.Record.__qualname__,
        )
        return_shells = _admit(module, "result", (identity,))
        assert len(return_shells) == 1
        for authority, row in ((PARAMETER_ANNOTATION, (module.__name__, "read", "record")),
                               (FUNCTION_RETURN_ANNOTATION, (module.__name__, "result"))):
            ref = book.latest_ref(authority, row)
            causes = {cell for cell, _ in book.edges_into(ref)}
            declaration = next(cell for cell in causes if cell.page == CLASS_DECLARATION)
            callable_ref = next(cell for cell in causes if cell.page == STATIC_SYMBOL_DEFINITION)
            assert declaration.row == (module.__name__, module.Record.__qualname__)
            assert callable_ref in {cell for cell, _ in book.edges_into(declaration)}
            field = book.latest_ref(CLASS_FIELD_DECLARATION, (*declaration.row, "optional_value"))
            assert declaration in {cell for cell, _ in book.edges_into(field)}
        assert CorrelationTable._annotation_class_admission_findings(SimpleNamespace(metadata={"identity_book": book})) == []
    finally:
        end_identity_book(token)


def test_annotated_return_shell_enters_existing_record_schema_publisher(
    tmp_path, monkeypatch,
):
    from src.compiler.fortran_c_shell import _authored_dataclass_record_views

    module = _module(tmp_path, monkeypatch, "annotation_return_record_schema")
    book, token = begin_identity_book()
    try:
        identity = module.Record.__module__ + "." + module.Record.__qualname__
        shells = _admit(module, "result", (identity,))
        projection_schemas = {}
        _authored_dataclass_record_views(
            ast.Module(body=list(shells), type_ignores=[]),
            projection_schemas=projection_schemas,
            carried_declarations=True,
        )

        schema = projection_schemas["Record"]
        assert schema["source_record_view_schema"] == (
            module.__name__, identity,
        )
        assert schema["fields"]["optional_value"] == {
            "storage": "scalar", "dtype": "int64", "rank": 0,
            "mutable": False, "optional": True,
        }
        assert book.latest_ref(
            SOURCE_RECORD_VIEW_SCHEMA,
            (module.__name__, identity),
        ) is not None
    finally:
        end_identity_book(token)


def test_compact_result_uses_its_reached_imported_tensor_declaration():
    import contextlib
    import io
    from pathlib import Path

    from src.common.tensors.abstraction import AbstractTensor
    from src.common.tensors.compression.octet_lz import _compact
    from src.common.tensors.topological_reducer import (
        _source_numeric_scope, reduce_abstract_tensor_topology,
    )
    from src.compiler.concordance_declarations import FUNCTION_ADDRESS, SOURCE_CALL_RESULT_IDENTITY
    from src.compiler.extraction_contract import ExtractionContract
    from src.transmogrifier.graph.graph_express2 import ProcessGraph

    book, token = begin_identity_book()
    try:
        graph = ProcessGraph(materialize_memory=False)
        policy = ExtractionContract(
            Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            graph.build_from_ast(
                ast.parse("def root(mask: AbstractTensor, values: AbstractTensor):\n"
                          "    return _compact(mask, values).shape[0]\n"),
                resolve_unresolved_parents=True, parent_include=policy,
                parent_bindings={"AbstractTensor": AbstractTensor, "_compact": _compact},
                pursuit_roots=("root",),
            )
            reduce_abstract_tensor_topology(graph)
        caller = graph.function_table.entry("root").graph
        node, = (n for n, data in caller.G.nodes(data=True)
                 if isinstance(data.get("expr_obj"), ast.Call))
        declaration = book.latest_ref(CLASS_DECLARATION, (
            AbstractTensor.__module__, AbstractTensor.__qualname__,
        ))
        annotation = book.latest_ref(FUNCTION_RETURN_ANNOTATION, (
            _compact.__module__, _compact.__qualname__,
        ))
        assert declaration in {cell for cell, _ in book.edges_into(annotation)}
        result = book.latest_ref(SOURCE_CALL_RESULT_IDENTITY, (_source_numeric_scope(caller), node))
        causes = {cell for cell, _ in book.edges_into(result)}
        assert {annotation, declaration} <= causes
        assert any(cell.page == FUNCTION_ADDRESS for cell in causes)
        assert caller.G.nodes[node]["attributes"]["result_class_ref"] == (
            "src.common.tensors.abstraction.AbstractTensor"
        )
        assert not CorrelationTable._annotation_class_admission_findings(
            SimpleNamespace(metadata={"identity_book": book})
        )
    finally:
        end_identity_book(token)


def test_same_named_imported_class_cannot_satisfy_another_modules_contract(tmp_path, monkeypatch):
    left = _module(tmp_path, monkeypatch, "annotation_import_left")
    right = _module(tmp_path, monkeypatch, "annotation_import_right")
    book, token = begin_identity_book()
    try:
        identity = left.Record.__module__ + "." + left.Record.__qualname__
        assert _admit(right, "read", (identity,)) == ()
        page = book.pages.get(CLASS_DECLARATION.name)
        assert page is None or not tuple(page.rows())
    finally:
        end_identity_book(token)


def test_source_local_return_record_needs_no_external_boundary_record(
    tmp_path, monkeypatch,
):
    module = _module(tmp_path, monkeypatch, "annotation_local_return")
    book, token = begin_identity_book()
    try:
        assert _admit(module, "read", ()) == ()
        shells = _admit(module, "result", ())
        assert len(shells) == 1
        assert shells[0]._python_source_identity == (
            module.__name__, module.Record.__qualname__,
        )
        assert book.latest_ref(
            FUNCTION_RETURN_ANNOTATION, (module.__name__, "result"),
        ) is not None
    finally:
        end_identity_book(token)


def test_admitted_class_carries_its_method_return_record_declaration(
    tmp_path, monkeypatch,
):
    module = _module(tmp_path, monkeypatch, "annotation_class_return")
    definition = _source_ast_definition(module.Factory)
    shells = _source_owner_annotation_declaration_shells(
        module.Factory, source_definition=definition, record_identities=(),
    )
    assert len(shells) == 1
    assert shells[0]._python_source_identity == (
        module.__name__, module.Record.__qualname__,
    )


def test_return_reader_refuses_two_declared_classes_with_the_same_name(tmp_path, monkeypatch):
    from src.compiler.intrinsic_result_layouts import declared_return_class

    left = _module(tmp_path, monkeypatch, "return_left")
    right = _module(tmp_path, monkeypatch, "return_right")
    book, token = begin_identity_book()
    try:
        _admit(left, "result", ())
        _admit(right, "result", ())
        row = (left.__name__, "result")
        assert declared_return_class(book, row)[0] == left.__name__ + ".Record"
        foreign = book.latest_ref(CLASS_DECLARATION, (right.__name__, "Record"))
        book.post(
            FUNCTION_RETURN_ANNOTATION, row, book.page(FUNCTION_RETURN_ANNOTATION).latest(row),
            stage=INGESTION, provenance=Derived((foreign,)), mode=Mode.CONCORD,
        )
        assert declared_return_class(book, row) == (None, ())
    finally:
        end_identity_book(token)


def test_audit_refuses_foreign_class_added_to_an_annotation(tmp_path, monkeypatch):
    left = _module(tmp_path, monkeypatch, "annotation_import_left")
    right = _module(tmp_path, monkeypatch, "annotation_import_right")
    book, token = begin_identity_book()
    try:
        for module in (left, right):
            _admit(module, "read", (module.Record.__module__ + "." + module.Record.__qualname__,))
        right_ref = book.latest_ref(CLASS_DECLARATION, (right.__name__, right.Record.__qualname__))
        row = (left.__name__, "read", "record")
        book.post(PARAMETER_ANNOTATION, row, book.page(PARAMETER_ANNOTATION).latest(row),
                  stage=INGESTION, provenance=Derived((right_ref,)), mode=Mode.CONCORD)
        findings = CorrelationTable._annotation_class_admission_findings(SimpleNamespace(metadata={"identity_book": book}))
        assert any(item.kind == "annotation-class-admission-disagreement" for item in findings)
    finally:
        end_identity_book(token)


def test_real_dt_imported_optional_field_has_declaration_before_planning(monkeypatch):
    from pathlib import Path
    from src.compiler.identity_concordance import current_identity_book
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from llvm_dt_system import dt_system_contract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.common.tensors import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
    class Captured(Exception):
        pass
    def capture(graph):
        book = current_identity_book()
        fields = book.page(CLASS_FIELD_DECLARATION)
        rows = tuple(row for row in fields.rows()
                     if row[0] == "src.common.dt_system.dt_controller" and row[-1] == "energy_exchange_fraction")
        assert len(rows) == 1
        field = book.latest_ref(CLASS_FIELD_DECLARATION, rows[0])
        declarations = tuple(ref for ref, _ in book.edges_into(field) if ref.page == CLASS_DECLARATION)
        assert len(declarations) == 1 and declarations[0].row == rows[0][:2]
        assert CorrelationTable._annotation_class_admission_findings(SimpleNamespace(metadata={"identity_book": book})) == []
        raise Captured
    source = "from src.common.dt_system.dt_controller import _propose_dt_pen\ndef root(metrics, targets):\n    return _propose_dt_pen(metrics, targets, 1.0, None, 0.5)\n"
    with pytest.raises(Captured):
        lower_ast_source_to_ssa(source, "root", extraction_contract=dt_system_contract("root", (), 1, 1),
                                python_bindings={"AbstractTensor": AbstractTensor},
                                tensor_ssa_reference=c_backend_repository_ssa_reference(),
                                resolved_process_graph_sink=capture, progress=lambda _: None, progress_bars=False)


def test_builtin_annotations_do_not_require_record_declarations(tmp_path, monkeypatch):
    module = _module(tmp_path, monkeypatch, "annotation_import_scalar")
    book, token = begin_identity_book()
    try:
        identity = module.Record.__module__ + "." + module.Record.__qualname__
        assert _admit(module, "scalar", (identity,)) == ()
        page = book.pages.get(CLASS_DECLARATION.name)
        assert page is None or not tuple(page.rows())
        assert CorrelationTable._annotation_class_admission_findings(SimpleNamespace(metadata={"identity_book": book})) == []
    finally:
        end_identity_book(token)


def test_audit_refuses_field_declaration_without_its_admitted_class_cause(tmp_path, monkeypatch):
    module = _module(tmp_path, monkeypatch, "annotation_import_unlinked")
    book, token = begin_identity_book()
    try:
        _admit(module, "read", (module.Record.__module__ + "." + module.Record.__qualname__,))
        row = (module.__name__, "read", "record")
        annotation = book.latest_ref(PARAMETER_ANNOTATION, row)
        declaration = next(ref for ref, _ in book.edges_into(annotation) if ref.page == CLASS_DECLARATION)
        fact = book.page(CLASS_FIELD_DECLARATION).latest((*declaration.row, "optional_value"))
        book.post(CLASS_FIELD_DECLARATION, (*declaration.row, "unlinked"), fact,
                  stage=INGESTION, provenance=Derived((annotation,)), mode=Mode.CONCORD)
        findings = CorrelationTable._annotation_class_admission_findings(SimpleNamespace(metadata={"identity_book": book}))
        assert any("unlinked" in item.detail for item in findings)
    finally:
        end_identity_book(token)
