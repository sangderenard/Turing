import ast
import ctypes
import os
from pathlib import Path

import networkx as nx
import pytest

from src.compiler.ir_sequence_tables import (
    SSASequenceShortfallCode,
    lower_sequence_add,
    lower_sequence_fill,
    lower_sequence_aggregate_constants,
    lower_sequence_append,
    lower_record_sequence_append_with_child_copy,
    lower_sequence_append_slice,
    lower_sequence_pack_bits,
    lower_sequence_prepend,
    lower_sequence_prepend_packed_bytes,
    lower_sequence_sort,
    lower_sequence_extend,
    lower_sequence_insert,
    lower_glyph_token_copy,
    schedule_joined_sequence_mutations,
    lower_table_delete,
    lower_table_lookup,
    lower_table_store,
)
from src.compiler.control_source import (
    ControlProgram,
    ControlSequenceMutation,
    LoopBlock,
    SequenceBlock,
)
from src.compiler.precompile_to_ssa import (
    lower_control_sections_to_ssa,
)
from src.compiler.ssa_fortran_backend import FortranEmissionError, emit_module
from src.compiler.ssa_fortran_backend import fortran_compiler
from src.compiler.fortran_c_shell import (
    _authored_complete_record_schemas,
    _authored_dataclass_record_views,
    _scalar_source_transforms,
    compile_fortran_module_c_shell,
    lower_ast_source_to_ssa,
)
from src.compiler.concordance_declarations import (
    CLASS_DECLARATION,
    CLASS_FIELD_DECLARATION,
    INGEST_SOURCE,
    INGESTION,
    SOURCE_RECORD_VIEW_SCHEMA,
    SSA_VALUE,
    SSAValueFact,
    SSAValueOrigin,
)
from src.compiler.identity_concordance import (
    ConcordanceRefusal,
    Mode,
    Novel,
    current_identity_book,
)
from src.transmogrifier.ssa import (
    BasicBlock,
    Function,
    IRModule,
    Instr,
    SSASequenceCapacityPolicy,
    SSASequenceDescriptor,
    SSAChildTablePoolDescriptor,
    SSASequenceTable,
    SSAValue,
    SSARecordDescriptor,
    SSARecordFieldDescriptor,
    SSARecordFieldStorage,
    SSARecordTable,
)


def _seed_value(scope, value_id, dtype="int64"):
    """A test-authored value's ``ssa_value`` root: the test is its
    ingestion, as a source construct's span is a root.  A descriptor a
    test registers stands on the cells of the values it names."""

    return current_identity_book().post(
        SSA_VALUE, (scope, int(value_id)),
        SSAValueFact(dtype, (), SSAValueOrigin.MINTED),
        stage=INGESTION, provenance=Novel(INGEST_SOURCE, ()),
        mode=Mode.CONCORD,
    )

def _assert_native_feeds_match_python(source, feeds, tmp_path):
    """Compile authored ``source`` through the public entry to C and require
    each native output to equal Python's answer in value and Python type."""

    import numpy as np

    from src.compiler.ssa_c_backend import emit_ssa_to_c

    namespace = {"__name__": "authored_probe"}
    exec(compile(source, "authored_probe", "exec", dont_inherit=True), namespace)
    expected = namespace["root"](**feeds)
    expected = list(expected) if isinstance(expected, tuple) else [expected]
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="authored_probe",
        extraction_contract="extraction_contracts/program_extraction.yaml",
        progress=lambda _message: None,
    )
    root = module.functions[exports[0]]
    parameters = dict(root.metadata["parameter_names"])
    (returned,) = [
        instruction.args
        for block in root.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Ret"
    ]
    artifact = emit_ssa_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "native")
    execution = artifact.prepare_execution({
        parameters[name]: np.array([value]) for name, value in feeds.items()
    }).run()
    assert len(returned) == len(expected)
    for value, want in zip(returned, expected):
        buffer = execution.buffers[value.id]
        got = buffer.reshape(-1)[0].item()
        if isinstance(want, bool):
            got = bool(got) if buffer.dtype.kind in "biu" else got
        assert got == want and type(got) is type(want), (got, want, buffer.dtype)


def _ops(function):
    return [
        instruction.op
        for block in function.blocks.values()
        for instruction in block.instrs
    ]


def test_record_table_merges_complementary_views_of_same_record_identity():
    table = SSARecordTable()
    first = SSARecordFieldDescriptor(
        "left", SSARecordFieldStorage.SCALAR, value_ids=(2,), dtype="int64",
    )
    second = SSARecordFieldDescriptor(
        "right", SSARecordFieldStorage.SCALAR, value_ids=(3,), dtype="int64",
    )

    table.register(
        SSARecordDescriptor(1, "Frame", (first,)),
        sources=(_seed_value(table.owner, 2),),
    )
    merged = table.register(
        SSARecordDescriptor(1, "Frame", (second,)),
        sources=(_seed_value(table.owner, 3),),
    )

    assert merged.fields == (first, second)
    assert table.records[1] is merged


def test_record_table_still_rejects_conflicting_views_of_same_field():
    table = SSARecordTable()
    table.register(SSARecordDescriptor(1, "Frame", (
        SSARecordFieldDescriptor(
            "value", SSARecordFieldStorage.SCALAR,
            value_ids=(2,), dtype="int64",
        ),
    )), sources=(_seed_value(table.owner, 2),))

    with pytest.raises(ValueError, match="conflicting SSA record descriptor 1"):
        table.register(SSARecordDescriptor(1, "Frame", (
            SSARecordFieldDescriptor(
                "value", SSARecordFieldStorage.SCALAR,
                value_ids=(3,), dtype="int64",
            ),
        )), sources=(_seed_value(table.owner, 3),))


def test_joined_sequence_update_is_scheduled_after_concat_source():
    count_status = SSAValue(10, "int32")
    flat_status = SSAValue(11, "int32")
    source_status = SSAValue(12, "int32")
    count = Instr(
        "Call", [], count_status,
        attributes={
            "ssa_sequence_operation": "append_joined_count",
            "source_effect_node_id": 90,
        },
    )
    extend = Instr(
        "Call", [], flat_status,
        attributes={
            "ssa_sequence_operation": "extend_joined_bytes",
            "source_effect_node_id": 90,
            "joined_source_sequence_id": 50,
        },
    )
    function = Function("joined", [], {"entry": BasicBlock("entry", [
        count,
        extend,
        Instr("Store", [count_status, SSAValue(20)], None),
        Instr("Store", [flat_status, SSAValue(21)], None),
        Instr("Store", [SSAValue(22), SSAValue(23)], None,
              attributes={"sequence_id": 50,
                          "binding": "ssa_sequence_expression_reset"}),
        Instr("Call", [], source_status,
              attributes={"sequence_id": 50,
                          "ssa_sequence_operation": "append_slice"}),
        Instr("Store", [source_status, SSAValue(24)], None),
    ])})

    assert schedule_joined_sequence_mutations(function) == 1

    instructions = function.blocks["entry"].instrs
    assert instructions.index(count) > next(
        index for index, instruction in enumerate(instructions)
        if instruction.res is source_status
    )
    assert instructions.index(extend) == instructions.index(count) + 1
    assert extend.attributes["joined_sequence_scheduled_after_source"] == 50


def test_scalar_sequence_projections_retain_exact_authored_source_binding():
    graph = nx.DiGraph()
    graph.add_node(0, value_id=0, attributes={
        "binding_kind": "parameter", "binding_name": "text",
    })
    graph.add_node(3, value_id=3, attributes={})
    graph.add_node(
        5,
        value_id=5,
        expr_obj=ast.Call(
            func=ast.Name(id="len", ctx=ast.Load()),
            args=[ast.Name(id="encoded", ctx=ast.Load())],
            keywords=[],
        ),
        parents=[(3, "arg:0")],
        attributes={},
    )
    graph.add_node(10, value_id=10, attributes={
        "binding_kind": "parameter", "binding_name": "payload",
    })
    graph.add_node(
        11,
        value_id=11,
        expr_obj=ast.Call(
            func=ast.Name(id="len", ctx=ast.Load()),
            args=[ast.Name(id="payload", ctx=ast.Load())],
            keywords=[],
        ),
        parents=[(10, "arg:0")],
        attributes={},
    )

    assert _scalar_source_transforms(
        graph, ((3, 0, "text", "utf8"),)
    ) == (
        (5, "text", "utf8_length"),
        (11, "payload", "sequence_length"),
    )


def test_scalar_receiver_dict_truth_retains_exact_authored_projection():
    graph = nx.DiGraph()
    graph.add_node(0, value_id=0, attributes={
        "binding_kind": "parameter", "binding_name": "self",
    })
    graph.add_node(
        1,
        value_id=1,
        expr_obj=ast.Attribute(
            value=ast.Name(id="self", ctx=ast.Load()),
            attr="__dict__",
            ctx=ast.Load(),
        ),
        parents=[(0, "value")],
        attributes={"attribute": "__dict__"},
    )
    graph.add_node(2, value_id=2, attributes={"value": "_compressed_ram"})
    graph.add_node(
        3,
        value_id=3,
        expr_obj=ast.Call(
            func=ast.Attribute(
                value=ast.Attribute(
                    value=ast.Name(id="self", ctx=ast.Load()),
                    attr="__dict__",
                    ctx=ast.Load(),
                ),
                attr="get",
                ctx=ast.Load(),
            ),
            args=[ast.Constant("_compressed_ram")],
            keywords=[],
        ),
        parents=[(1, "operand"), (2, "arg:0")],
        attributes={},
    )
    graph.add_node(
        4,
        value_id=4,
        expr_obj=ast.If(
            test=ast.Constant(True), body=[ast.Pass()], orelse=[],
        ),
        parents=[(3, "test")],
        attributes={},
    )

    assert _scalar_source_transforms(graph, ()) == (
        (3, "self", "dict_truth:_compressed_ram"),
    )


def test_authored_dataclass_method_gets_only_its_exact_field_view():
    views = _authored_dataclass_record_views(ast.parse("""
from dataclasses import dataclass, field

@dataclass
class Builder:
    mode: str
    count: int
    locals: list[int] = field(default_factory=list)
    code: bytearray = field(default_factory=bytearray)

    def finish(self):
        return bytes(self.code) + bytes(self.locals)
"""))

    assert views["Builder.finish"] == {
        "self": {
            "identity": "Builder",
            "fields": {
                "code": {
                    "storage": "span", "dtype": "int64", "rank": 1,
                    "mutable": False,
                    "aggregate_kind": "bytearray",
                },
                "locals": {
                    "storage": "span", "dtype": "int64", "rank": 1,
                    "mutable": False,
                    "aggregate_kind": "list",
                },
            },
        }
    }


def test_authored_ordinary_class_infers_only_proven_receiver_state(tmp_path):
    _assert_native_feeds_match_python("""
class Builder:
    def __init__(self, first_value_id: int):
        self.next_value_id = first_value_id

    def fresh(self):
        value = self.next_value_id
        self.next_value_id += 1
        return value

    def delegated(self):
        return self.fresh()


def root(first: int):
    builder = Builder(first)
    a = builder.fresh()
    b = builder.delegated()
    return a, b, builder.next_value_id
""", {"first": 7}, tmp_path)


def test_authored_dataclass_annotation_infers_exact_parameter_fields():
    views = _authored_dataclass_record_views(ast.parse("""
from dataclasses import dataclass

@dataclass(frozen=True)
class Limits:
    group_count: tuple[int, int, int]
    invocations: int
    opaque: object

def choose(work: int, *, limits: Limits):
    return min(work, limits.group_count[0], limits.invocations)
"""))

    assert views["choose"]["limits"] == {
        "identity": "Limits",
        "fields": {
            "group_count": {
                "storage": "span", "dtype": "int64", "rank": 1,
                "mutable": False, "aggregate_kind": "tuple",
                "fixed_length": 3,
            },
            "invocations": {
                "storage": "scalar", "dtype": "int64", "rank": 0,
                "mutable": False,
            },
        },
    }


def test_annotated_parameter_method_inherits_the_callee_record_view():
    views = _authored_dataclass_record_views(ast.parse("""
from dataclasses import dataclass, field

@dataclass
class Builder:
    label: str
    locals: list[int] = field(default_factory=list)
    code: bytearray = field(default_factory=bytearray)

    def finish(self):
        return bytes(self.locals) + bytes(self.code)

def emit(body: Builder):
    return body.finish()
"""))

    assert views["emit"]["body"] == {
        "identity": "Builder",
        "fields": {
            "code": {
                "storage": "span", "dtype": "int64", "rank": 1,
                "mutable": False, "aggregate_kind": "bytearray",
            },
            "locals": {
                "storage": "span", "dtype": "int64", "rank": 1,
                "mutable": False, "aggregate_kind": "list",
            },
        },
    }


def test_authored_constructor_schema_keeps_tuple_slots_and_object_references():
    schemas = _authored_complete_record_schemas(ast.parse("""
from dataclasses import dataclass

@dataclass(frozen=True)
class Plan:
    count: int
    geometry: tuple[int, int, int]

@dataclass
class Partial:
    count: int
    opaque: object
"""))

    assert schemas == {
        "Partial": {
            "identity": "Partial",
            "source_derived": True,
            "fields": {
                "count": {
                    "storage": "scalar", "dtype": "int64", "rank": 0,
                    "mutable": False,
                },
                "opaque": {
                    "storage": "reference", "dtype": "opaque_ref", "rank": 0,
                    "mutable": False,
                },
            },
        },
        "Plan": {
            "identity": "Plan",
            "source_derived": True,
            "fields": {
                "count": {
                    "storage": "scalar", "dtype": "int64", "rank": 0,
                    "mutable": False,
                },
                "geometry": {
                    "storage": "span", "dtype": "int64", "rank": 1,
                    "mutable": False, "aggregate_kind": "tuple",
                    "fixed_length": 3,
                },
            },
        },
    }


def test_bare_tuple_constructor_field_is_an_opaque_native_reference():
    """No element layout is inferred when the annotation does not state one."""

    schemas = _authored_complete_record_schemas(ast.parse("""
from dataclasses import dataclass

@dataclass(frozen=True)
class Ref:
    row: tuple
"""))

    assert schemas["Ref"]["fields"]["row"] == {
        "storage": "reference", "dtype": "opaque_ref", "rank": 0,
        "mutable": False,
    }


def test_partial_receiver_mapping_keeps_exact_projection_row_record():
    projection_schemas = {}
    views = _authored_dataclass_record_views(ast.parse("""
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class Page:
    name: str
    payload: Any

class Registry:
    pages: dict[str, Page]

    def page(self, name: str):
        return self.pages.get(name)
"""), projection_schemas=projection_schemas)

    assert views["Registry.page"]["self"]["fields"]["pages"] == {
        "storage": "keyed",
        "dtype": "int64",
        "rank": 1,
        "mutable": False,
        "key_encoding": "string_token",
        "value_record": "Page",
    }
    page_schema = projection_schemas["Page"]
    source_row = tuple(page_schema["source_record_view_schema"])
    assert source_row[0].startswith("<string:")
    assert source_row[0].endswith(">")
    assert page_schema == {
        "identity": "Page",
        "fields": {
            "name": {
                "storage": "span", "dtype": "int64", "rank": 1,
                "mutable": False, "aggregate_kind": "str",
            },
            "payload": {
                "storage": "reference", "dtype": "opaque_ref", "rank": 0,
                "mutable": False,
            },
        },
        "source_derived": True,
        "projection_complete": True,
        "constructor_complete": False,
        "source_record_view_schema": source_row,
    }
    book = current_identity_book()
    receipt = book.latest_ref(
        SOURCE_RECORD_VIEW_SCHEMA, source_row,
    )
    assert receipt is not None
    sources = {
        source.page.name
        for source, _stage in book.edges_into(receipt)
    }
    assert CLASS_DECLARATION.name in sources
    assert CLASS_FIELD_DECLARATION.name in sources


def test_keyed_record_value_derives_nested_enum_row_table_columns():
    source = """
from dataclasses import dataclass
from enum import Enum, IntEnum

class RowKind(Enum):
    NAME = "name"
    INDEX = "index"

class LogLevel(IntEnum):
    OFF = 0
    FULL = 1

@dataclass(frozen=True)
class RowField:
    name: str
    kind: RowKind

@dataclass(frozen=True)
class Page:
    name: str
    row_fields: tuple[RowField, ...]
    rows_level: LogLevel

class Registry:
    pages: dict[str, Page]

    def page(self, name: str):
        return self.pages.get(name)
"""
    schemas = _authored_complete_record_schemas(ast.parse(source))
    assert schemas["RowField"]["fields"]["kind"] == {
        "storage": "scalar", "dtype": "int64", "rank": 0,
        "mutable": False, "token_vocabulary": ("name", "index"),
    }
    assert schemas["Page"]["fields"]["rows_level"] == {
        "storage": "scalar", "dtype": "int64", "rank": 0,
        "mutable": False,
    }

    contract = (
        Path(__file__).resolve().parents[1]
        / "extraction_contracts"
        / "program_extraction.yaml"
    )
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "Registry.page", extraction_contract=contract,
        runtime_closure_only=True, progress=lambda _message: None,
        progress_bars=False,
    )
    function = module.functions[exports[0]]
    nested_fields = {
        str(value.accounting["program_abi_field"]): str(value.dtype)
        for value in function.args
        if (value.accounting or {}).get("program_abi_field")
    }
    assert nested_fields["pages[].row_fields.columns.name"] == "int64"
    assert nested_fields["pages[].row_fields.columns.kind"] == "int64"
    assert nested_fields["pages[].row_fields.lengths"] == "int64"
    assert nested_fields["pages[].row_fields.row_stride"] == "int64"
    assert nested_fields["pages[].rows_level.column"] == "int64"


def test_optional_nested_record_view_is_derived_from_both_class_declarations():
    projection_schemas = {}
    views = _authored_dataclass_record_views(ast.parse("""
from dataclasses import dataclass, field

@dataclass
class Book:
    rows: dict[int, int] = field(default_factory=dict)

@dataclass
class Page:
    book: Book | None = None

    def fork(self, scope: int):
        book = self.book
        if book is None:
            return None
        return book.rows.get(scope)
"""), projection_schemas=projection_schemas)

    expected_field = {
        "storage": "record", "record": "Book", "rank": 0,
        "mutable": False, "optional": True,
    }
    assert views["Page.fork"]["self"]["fields"]["book"] == expected_field
    assert projection_schemas["Page"]["fields"]["book"] == expected_field

    source_row = tuple(
        projection_schemas["Page"]["source_record_view_schema"]
    )
    book = current_identity_book()
    receipt = book.latest_ref(SOURCE_RECORD_VIEW_SCHEMA, source_row)
    class_sources = {
        source.row[1]
        for source, _stage in book.edges_into(receipt)
        if source.page.name == CLASS_DECLARATION.name
    }
    assert {"Book", "Page"} <= class_sources


def test_projection_only_record_schema_refuses_constructor_materialization():
    contract = (
        Path(__file__).resolve().parents[1]
        / "extraction_contracts"
        / "program_extraction.yaml"
    )
    with pytest.raises(
        ConcordanceRefusal,
        match="only an exact projection view is available",
    ):
        lower_ast_source_to_ssa("""
from dataclasses import dataclass

@dataclass(frozen=True)
class Page:
    name: int
    payload: complex

def build(name: int, payload: int):
    return Page(name, payload)
""", "build", extraction_contract=contract)


def test_authored_schema_keeps_literal_vocabulary_and_optional_scalar_tag():
    schemas = _authored_complete_record_schemas(ast.parse("""
from dataclasses import dataclass
from typing import Literal

@dataclass(frozen=True)
class ImportRow:
    kind: Literal["func", "memory"]
    minimum: int | None = None
"""))

    assert schemas["ImportRow"]["fields"] == {
        "kind": {
            "storage": "scalar", "dtype": "int64", "rank": 0,
            "mutable": False,
            "token_vocabulary": ("func", "memory"),
        },
        "minimum": {
            "storage": "scalar", "dtype": "int64", "rank": 0,
            "mutable": False, "optional": True, "default": None,
        },
    }


def _sequence(sequence_id, base, *, key_columns=(), live=False, dynamic=False):
    return SSASequenceDescriptor(
        sequence_id=sequence_id,
        column_value_ids=(base,),
        length_address_id=base + 1,
        capacity_value_id=base + 2,
        column_dtypes=("int64",),
        key_columns=key_columns,
        live_flags_value_id=base + 3 if live else None,
        capacity_policy=(
            SSASequenceCapacityPolicy.DYNAMIC
            if dynamic
            else SSASequenceCapacityPolicy.FIXED
        ),
    )


def test_list_descriptor_allows_duplicates_and_lowers_direct_memory_insert():
    descriptor = _sequence(1, 10)
    lowering = lower_sequence_append(descriptor)

    assert descriptor.allows_duplicates
    assert lowering.complete
    function = lowering.functions[0]
    assert "unique_scan_header" not in function.blocks
    assert {"GetElementPtr", "Store", "Load", "Lt", "CondBr"} <= set(_ops(function))
    assert function.metadata["allows_duplicates"] is True
    assert function.metadata["ssa_sequence_operation"] == "append"


def test_glyph_token_copy_is_composed_from_keyed_lookup_and_sequence_append():
    destination = _sequence(71, 710)
    vocabulary = SSASequenceDescriptor(
        sequence_id=72,
        column_value_ids=(720, 721, 722),
        length_address_id=723,
        capacity_value_id=724,
        status_address_id=725,
        column_dtypes=("int64", "int64", "int64"),
        key_columns=(0, 1),
    )

    lowering = lower_glyph_token_copy(destination, vocabulary)

    assert lowering.complete
    lookup, append, function = lowering.functions
    assert lookup.metadata["ssa_sequence_operation"] == "lookup"
    assert append.metadata["ssa_sequence_operation"] == "append"
    assert function.metadata["ssa_sequence_operation"] == (
        "glyph_token_lookup_copy"
    )
    calls = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
    ]
    assert {call.attributes["callee"] for call in calls} == {
        lookup.name, append.name, "turing_validation_error",
    }
    assert any(
        call.attributes.get("failure") == "unknown_string_token"
        for call in calls
    )
    assert function.metadata["status_values"] == {
        "unknown_token": 0, "complete": 1, "capacity_exhausted": 2,
    }


def test_sequence_sort_is_stable_repository_ssa_over_complete_rows():
    descriptor = SSASequenceDescriptor(
        sequence_id=1,
        column_value_ids=(10, 11),
        length_address_id=12,
        capacity_value_id=13,
        column_dtypes=("int64", "float64"),
    )
    scratch = SSASequenceDescriptor(
        sequence_id=2,
        column_value_ids=(20, 21),
        length_address_id=22,
        capacity_value_id=23,
        column_dtypes=("int64", "float64"),
    )

    order = SSASequenceDescriptor(
        sequence_id=3,
        column_value_ids=(30, 31),
        length_address_id=32,
        capacity_value_id=33,
        column_dtypes=("int64", "int64"),
    )

    lowering = lower_sequence_sort(descriptor, scratch, order, key_column=0)

    assert lowering.complete
    function = lowering.functions[0]
    assert function.metadata["ssa_sequence_operation"] == "sort"
    assert function.metadata["algorithm"] == "batch_rank_merge_sort"
    assert function.metadata["stable"] is True
    # Branch-free selection inside the data-parallel passes.
    assert {
        "Phi", "Le", "Load", "Store", "CondBr", "Select", "FloorDiv",
    } <= set(_ops(function))
    assert not any(
        instruction.op == "Call"
        for block in function.blocks.values()
        for instruction in block.instrs
    )

    from src.compiler.ssa_self_check import check_definition_dominance
    module = IRModule({function.name: function})
    assert check_definition_dominance(module) == []


def test_sequence_sort_can_compare_resident_mapping_keys():
    descriptor = SSASequenceDescriptor(
        sequence_id=31,
        column_value_ids=(310,),
        length_address_id=311,
        capacity_value_id=312,
        column_dtypes=("int64",),
    )
    scratch = SSASequenceDescriptor(
        sequence_id=32,
        column_value_ids=(320,),
        length_address_id=321,
        capacity_value_id=322,
        column_dtypes=("int64",),
    )
    positions = SSASequenceDescriptor(
        sequence_id=33,
        column_value_ids=(330, 331),
        length_address_id=332,
        capacity_value_id=333,
        status_address_id=334,
        column_dtypes=("int64", "int64"),
        key_columns=(0,),
    )

    order = SSASequenceDescriptor(
        sequence_id=34,
        column_value_ids=(340, 341, 342),
        length_address_id=343,
        capacity_value_id=344,
        column_dtypes=("int64", "int64", "int64"),
    )

    lowering = lower_sequence_sort(
        descriptor, scratch, order, key_mapping=positions,
    )

    assert lowering.complete
    assert len(lowering.functions) == 2
    lookup, function = lowering.functions
    calls = [
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
    ]
    assert lookup.metadata["ssa_sequence_operation"] == "lookup"
    assert lookup.metadata["required"] is True
    assert any(
        instruction.attributes.get("failure") == "required_key_absent"
        for block in lookup.blocks.values()
        for instruction in block.instrs
    )
    # Keys are looked up once per row, in the key pass; the merge passes
    # compare stored keys and never call.
    assert len(calls) == 1
    assert {call.attributes["callee"] for call in calls} == {lookup.name}
    assert function.metadata["key_mapping_sequence_id"] == 33

    from src.compiler.ssa_self_check import check_definition_dominance
    module = IRModule({item.name: item for item in lowering.functions})
    assert check_definition_dominance(module) == []


def test_sequence_helper_fresh_ids_reserve_non_argument_descriptor_identities():
    descriptor = SSASequenceDescriptor(
        sequence_id=46,
        column_value_ids=(46,),
        length_address_id=71,
        capacity_value_id=72,
        status_address_id=73,
        column_dtypes=("int64",),
    )

    function = lower_sequence_append(descriptor).functions[0]
    reserved = {46, 71, 72, 73}
    helper_inputs = {
        value.id for value in function.args
        if value.id not in {46, 71, 72}
    }
    helper_results = {
        instruction.res.id
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.res is not None
    }

    assert helper_inputs
    assert helper_inputs.isdisjoint(reserved)
    assert helper_results.isdisjoint(reserved)
    # Fresh identities now come from the shared flagged namespace, not the
    # old helper-local max(id)+1 counter. Noncollision is the contract.
    from src.compiler.id_space import MINTED
    assert all(value_id & MINTED for value_id in helper_inputs | helper_results)
    assert min(helper_inputs | helper_results) > max(reserved)


def test_set_descriptor_retains_linear_unique_key_and_live_row_policy():
    descriptor = _sequence(2, 20, key_columns=(0,), live=True)
    lowering = lower_sequence_add(descriptor)

    assert not descriptor.allows_duplicates
    assert descriptor.retains_deleted_rows
    assert lowering.complete
    function = lowering.functions[0]
    assert "unique_scan_header" in function.blocks
    assert "duplicate" in function.blocks
    assert {"Phi", "Eq", "LAnd", "GetElementPtr", "Load"} <= set(_ops(function))
    assert function.metadata["key_columns"] == (0,)
    assert function.metadata["ssa_sequence_operation"] == "add"


def test_table_delete_lookup_and_store_share_live_flag_contract():
    descriptor = SSASequenceDescriptor(
        sequence_id=8,
        column_value_ids=(80, 81),
        length_address_id=82,
        capacity_value_id=83,
        status_address_id=84,
        column_dtypes=("int64", "int64"),
        key_columns=(0,),
        live_flags_value_id=85,
    )

    lookup = lower_table_lookup(descriptor).functions[0]
    store = lower_table_store(descriptor).functions[0]
    delete = lower_table_delete(descriptor).functions[0]

    assert {"LAnd", "Load"} <= set(_ops(lookup))
    assert {"LAnd", "Load", "Store"} <= set(_ops(store))
    assert {"LAnd", "Load", "Store"} <= set(_ops(delete))
    assert delete.metadata["status_values"] == {"missing": 0, "deleted": 4}
    assert delete.metadata["ssa_sequence_operation"] == "table_delete"
    for function in (lookup, store, delete):
        assert descriptor.live_flags_value_id in function.metadata[
            "sequence_array_argument_ids"
        ]


def test_multicolumn_table_key_compares_and_passes_every_component():
    descriptor = SSASequenceDescriptor(
        sequence_id=9,
        column_value_ids=(90, 91, 92, 93),
        length_address_id=94,
        capacity_value_id=95,
        status_address_id=96,
        column_dtypes=("int64", "int64", "int64", "int64"),
        key_columns=(0, 1, 2),
        live_flags_value_id=97,
    )

    lookup = lower_table_lookup(descriptor).functions[0]
    store = lower_table_store(descriptor).functions[0]
    delete = lower_table_delete(descriptor).functions[0]

    # storage + status + three authored key components (+ value for store)
    assert len(lookup.args) == 11
    assert len(delete.args) == 11
    assert len(store.args) == 12
    for function in (lookup, store, delete):
        assert _ops(function).count("Eq") == 3
        assert _ops(function).count("LAnd") >= 3
        assert function.metadata["key_columns"] == (0, 1, 2)


def test_table_store_updates_every_physical_value_column():
    descriptor = SSASequenceDescriptor(
        sequence_id=10,
        column_value_ids=(100, 101, 102, 103),
        length_address_id=104,
        capacity_value_id=105,
        status_address_id=106,
        column_dtypes=("int64", "bool", "int64", "int64"),
        key_columns=(0,),
    )

    store = lower_table_store(descriptor).functions[0]

    # Four storage columns + length/capacity + status + one key + three
    # physical value components.
    assert len(store.args) == 11
    assert _ops(store).count("Store") >= 10
    assert store.metadata["key_columns"] == (0,)


def test_runtime_sequence_replication_is_fixed_arena_fill_cfg():
    descriptor = SSASequenceDescriptor(
        sequence_id=12,
        column_value_ids=(120,),
        length_address_id=121,
        capacity_value_id=122,
        status_address_id=123,
        column_dtypes=("int64",),
    )

    function = lower_sequence_fill(descriptor).functions[0]

    assert function.metadata["ssa_sequence_operation"] == "fill"
    assert {"Phi", "Le", "Lt", "GetElementPtr", "Store", "CondBr"} <= set(
        _ops(function)
    )
    assert "fill_header" in function.blocks
    assert "capacity_exhausted" in function.blocks


def test_sequence_append_slice_normalizes_bounds_and_copies_between_arenas():
    destination = _sequence(13, 130)
    source = SSASequenceDescriptor(
        sequence_id=14,
        column_value_ids=(140,),
        length_address_id=141,
        capacity_value_id=142,
        column_dtypes=("int64",),
        writable=False,
    )

    lowering = lower_sequence_append_slice(destination, source)

    assert lowering.complete
    function = lowering.functions[0]
    assert function.metadata["ssa_sequence_operation"] == "append_slice"
    assert function.metadata["slice_step"] == 1
    assert {"Phi", "Lt", "Gt", "Le", "Load", "Store"} <= set(
        _ops(function)
    )
    assert "lower_negative" in function.blocks
    assert "upper_negative" in function.blocks
    assert "capacity_exhausted" in function.blocks


def test_dynamic_sequence_append_slice_reserves_clipped_result_before_copy():
    destination = SSASequenceDescriptor(
        sequence_id=23,
        column_value_ids=(230,),
        length_address_id=231,
        capacity_value_id=232,
        status_address_id=233,
        column_dtypes=("int64",),
        capacity_policy=SSASequenceCapacityPolicy.DYNAMIC,
        heap_owner_value_id=234,
    )
    source = SSASequenceDescriptor(
        sequence_id=24,
        column_value_ids=(240,),
        length_address_id=241,
        capacity_value_id=242,
        status_address_id=243,
        column_dtypes=("int64",),
        capacity_policy=SSASequenceCapacityPolicy.DYNAMIC,
        heap_owner_value_id=244,
        writable=False,
    )

    lowering = lower_sequence_append_slice(
        destination, source, function_name="dynamic_slice_copy",
    )

    assert lowering.complete, lowering.shortfalls
    function, reserve = lowering.functions
    assert function.metadata["ssa_sequence_operation"] == "append_slice"
    assert reserve.metadata["ssa_sequence_operation"] == "reserve"
    calls = [
        instruction for block in function.blocks.values()
        for instruction in block.instrs if instruction.op == "Call"
    ]
    assert [call.attributes.get("callee") for call in calls] == [reserve.name]
    assert "append_slice_reserve" in function.blocks
    assert "capacity_exhausted" in function.blocks
    storage_formals = {int(formal.id): formal for formal in function.args}
    for instruction in function.blocks["append_slice_body"].instrs:
        if instruction.op != "GetElementPtr":
            continue
        base = instruction.args[0]
        if int(base.id) not in (230, 240):
            continue
        # The column row is int64; the dynamic column storage is a ptr.
        assert base is storage_formals[int(base.id)]
        assert base.dtype == "ptr"
    assert not any(
        instruction.attributes.get("failure") == "fixed_capacity_exhausted"
        for block in function.blocks.values()
        for instruction in block.instrs
    )


def test_dynamic_append_fixed_helper_uses_exact_ptr_column_formal():
    # The real _header bytearray has an int64 row in a ptr heap carrier.
    descriptor = SSASequenceDescriptor(
        sequence_id=15,
        column_value_ids=(15,),
        length_address_id=151,
        capacity_value_id=152,
        status_address_id=153,
        column_dtypes=("int64",),
        capacity_policy=SSASequenceCapacityPolicy.DYNAMIC,
        heap_owner_value_id=154,
    )
    lowering = lower_sequence_append(descriptor, function_name="header_append")
    assert lowering.complete, lowering.shortfalls
    fixed = next(function for function in lowering.functions
                 if function.name.endswith("__fixed"))
    column = next(value for value in fixed.args if value.id == 15)
    assert column.dtype == "ptr"
    stores = [instruction for block in fixed.blocks.values()
              for instruction in block.instrs
              if instruction.op == "GetElementPtr"
              and instruction.args[0].id == column.id]
    assert stores
    assert all(instruction.args[0] is column for instruction in stores)
    assert all(instruction.args[0].dtype == "ptr" for instruction in stores)


def test_sequence_pack_bits_is_nested_iterative_memory_ssa():
    destination = _sequence(15, 150)
    source = SSASequenceDescriptor(
        sequence_id=16,
        column_value_ids=(160,),
        length_address_id=161,
        capacity_value_id=162,
        column_dtypes=("int64",),
        writable=False,
    )

    lowering = lower_sequence_pack_bits(destination, source)

    assert lowering.complete
    function = lowering.functions[0]
    assert function.metadata["ssa_sequence_operation"] == "pack_bits"
    assert {"Phi", "Shl", "Or", "FloorDiv", "Load", "Store"} <= set(
        _ops(function)
    )
    assert "word_header" in function.blocks
    assert "bit_header" in function.blocks


def test_sequence_prepend_shifts_resident_rows_backwards():
    descriptor = _sequence(17, 170)

    lowering = lower_sequence_prepend(descriptor)

    assert lowering.complete
    function = lowering.functions[0]
    assert function.metadata["ssa_sequence_operation"] == "prepend"
    assert {"Phi", "Gt", "Sub", "Load", "Store"} <= set(_ops(function))
    assert "shift_header" in function.blocks
    assert "store_prefix" in function.blocks


def test_prepend_packed_bytes_shifts_then_packs_little_endian_words():
    destination = _sequence(18, 180)
    source = SSASequenceDescriptor(
        sequence_id=19,
        column_value_ids=(190,),
        length_address_id=191,
        capacity_value_id=192,
        column_dtypes=("int64",),
        writable=False,
    )

    lowering = lower_sequence_prepend_packed_bytes(destination, source)

    assert lowering.complete
    function = lowering.functions[0]
    assert function.metadata["ssa_sequence_operation"] == "prepend_packed_bytes"
    assert {"FloorDiv", "Shl", "Or", "Load", "Store"} <= set(_ops(function))
    assert "shift_header" in function.blocks
    assert "byte_header" in function.blocks


def test_nested_table_pool_is_structural_and_validated_against_function_values():
    pool = SSAChildTablePoolDescriptor(
        handle_column=1,
        column_value_ids=(90, 91),
        length_value_id=92,
        capacity_value_id=93,
        row_stride_value_id=94,
        status_value_id=95,
        live_flags_value_id=96,
        column_dtypes=("int64", "int64"),
    )
    descriptor = SSASequenceDescriptor(
        sequence_id=80,
        column_value_ids=(80, 81),
        length_address_id=82,
        capacity_value_id=83,
        status_address_id=84,
        column_dtypes=("int64", "int64"),
        key_columns=(0,),
        child_table_pool=pool,
    )
    function = Function(
        "nested_pool_probe",
        [SSAValue(value_id) for value_id in range(80, 96)],
        {"entry": BasicBlock("entry", [Instr("Ret", [], None)])},
    )
    module = IRModule(
        {function.name: function},
        sequence_tables={function.name: SSASequenceTable({80: descriptor})},
    )

    with pytest.raises(FortranEmissionError, match="child-table pool.*96"):
        emit_module(module, name="nested_pool_probe", extra_roots=(function.name,))
    assert descriptor.to_mapping()["child_table_pool"] == pool.to_mapping()


def test_record_append_snapshots_leaf_sequence_before_publishing_handle():
    pool = SSAChildTablePoolDescriptor(
        handle_column=2,
        column_value_ids=(90,),
        length_value_id=91,
        capacity_value_id=92,
        row_stride_value_id=93,
        status_value_id=94,
        column_dtypes=("int64",),
        key_columns=(),
    )
    destination = SSASequenceDescriptor(
        sequence_id=80,
        column_value_ids=(81, 82, 83),
        length_address_id=84,
        capacity_value_id=85,
        column_dtypes=("float64", "bool", "int64"),
        child_table_pool=pool,
    )
    source = SSASequenceDescriptor(
        sequence_id=100,
        column_value_ids=(101,),
        length_address_id=102,
        capacity_value_id=103,
        column_dtypes=("int64",),
    )

    lowering = lower_record_sequence_append_with_child_copy(
        destination, source
    )

    assert lowering.complete
    function = lowering.functions[0]
    assert function.metadata["ssa_sequence_operation"] == "append_child_copy"
    assert function.metadata["child_handle_column"] == 2
    assert set(function.blocks) >= {
        "entry", "copy_header", "copy_body", "publish_child",
        "capacity_exhausted", "inserted", "result",
    }
    assert {"Phi", "Le", "LAnd", "Load", "Store"} <= set(_ops(function))
    assert sum(
        instruction.op == "Store"
        for instruction in function.blocks["copy_body"].instrs
    ) == 1
    # Child length/status, all three outer columns, and the outer length are
    # published only after the snapshot loop completes.
    assert sum(
        instruction.op == "Store"
        for instruction in function.blocks["publish_child"].instrs
    ) == 6


def test_extend_uses_destination_insert_policy_not_source_policy():
    destination = _sequence(3, 30, key_columns=(0,))
    source = _sequence(4, 40)
    lowering = lower_sequence_extend(destination, source)

    assert lowering.complete
    insert, extend = lowering.functions
    assert "unique_scan_header" in insert.blocks
    assert extend.metadata["destination_key_columns"] == (0,)
    call = next(
        instruction
        for block in extend.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Call"
    )
    assert call.attributes["callee"] == insert.name
    assert {"Phi", "GetElementPtr", "Load", "Call"} <= set(_ops(extend))


def test_dynamic_growth_is_an_explicit_typed_shortfall():
    lowering = lower_sequence_insert(_sequence(5, 50, dynamic=True))

    assert not lowering.complete
    assert lowering.functions == ()
    assert lowering.shortfalls[0].code is (
        SSASequenceShortfallCode.DYNAMIC_GROWTH_UNAVAILABLE
    )


def _loop_with_mutation(mutation):
    return ControlProgram(LoopBlock(
        "i", "0", "4", "1", SequenceBlock(()),
        sequence_mutations=(mutation,),
        ))


def test_record_table_merges_access_capability_over_exact_storage():
    table = SSARecordTable()
    readonly = SSARecordFieldDescriptor(
        "value", SSARecordFieldStorage.SCALAR,
        storage_identity="Frame.value", value_ids=(2,), dtype="int64",
        writable=False,
    )
    writable = SSARecordFieldDescriptor(
        "value", SSARecordFieldStorage.SCALAR,
        storage_identity="Frame.value", value_ids=(2,), dtype="int64",
        writable=True,
    )

    # Both views stand on the one field value's cell.
    value = _seed_value(table.owner, 2)
    table.register(SSARecordDescriptor(1, "Frame", (readonly,)), sources=(value,))
    merged = table.register(
        SSARecordDescriptor(1, "Frame", (writable,)), sources=(value,),
    )

    assert len(merged.fields) == 1
    assert merged.fields[0].writable


_NATIVE_CONTRACT = (
    Path(__file__).resolve().parents[1]
    / "extraction_contracts" / "program_extraction.yaml"
)


def _assert_native_matches_python(source, argument, tmp_path):
    """Run authored ``root(argument)`` natively and in Python; compare both
    the value and its Python type (bool, int or float)."""
    import numpy as np

    from src.compiler.ssa_c_backend import emit_ssa_to_c

    namespace = {"__name__": "sequence_table_program"}
    exec(compile(source, "<program>", "exec", dont_inherit=True), namespace)
    expected = namespace["root"](argument)
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="sequence_table_program",
        extraction_contract=str(_NATIVE_CONTRACT), progress=lambda _: None,
    )
    root = module.functions[exports[0]]
    parameter = next(iter(dict(root.metadata["parameter_names"]).values()))
    (returned,) = next(
        instruction.args
        for block in root.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Ret"
    )
    artifact = emit_ssa_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "native")
    buffer = np.asarray(
        artifact.prepare_execution({parameter: np.array([argument])})
        .run().buffers[returned.id]
    ).reshape(-1)
    native = buffer.tolist()[0]
    kind = buffer.dtype.kind
    assert native == expected
    if isinstance(expected, bool):
        assert kind in "biu"
    elif isinstance(expected, int):
        assert kind in "iu"
    else:
        assert kind == "f"


def test_retained_loop_append_becomes_internal_sequence_ssa_call_and_table(
    tmp_path,
):
    source = (
        "def root(v: int) -> int:\n"
        "    items = []\n"
        "    for i in range(4):\n"
        "        items.append(v + i)\n"
        "    return len(items) * 100 + items[3]\n"
    )
    _assert_native_matches_python(source, 3, tmp_path)


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="no Fortran compiler installed",
)
def test_compiled_retained_loop_mutates_caller_sequence_record(tmp_path):
    program = _loop_with_mutation(ControlSequenceMutation(
        sequence_value_id=10,
        operator="append",
        argument_value_ids=(11,),
        effect_node_id=12,
        policy="duplicates",
    ))
    module, shortfalls, _ = lower_control_sections_to_ssa(
        program,
        identity_table={"items": (10,), "value": (11,)},
    )
    assert shortfalls == ()
    emitted = emit_module(
        module,
        name="compiled_sequence_record",
        extra_roots=tuple(module.functions),
    )
    artifact = compile_fortran_module_c_shell(
        emitted,
        {},
        tmp_path,
        entrypoint="planned_control",
        name="compiled_sequence_record",
        library=True,
    )
    descriptor = module.sequence_tables["planned_control"].by_id(10)
    assert descriptor is not None and descriptor.status_address_id is not None
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(Path(fortran_compiler()).resolve().parent))
    library = ctypes.CDLL(str(artifact.executable_path))
    function = library.planned_control
    entry = emitted.api.entry_point("planned_control")
    ctypes_by_name = {
        "c_int32": ctypes.c_int32,
        "c_int64": ctypes.c_int64,
        "c_double": ctypes.c_double,
    }
    function.argtypes = [
        (
            ctypes_by_name[parameter.ctypes_name]
            if parameter.passing == "value"
            else ctypes.POINTER(ctypes_by_name[parameter.ctypes_name])
        )
        for parameter in entry.parameters
    ]
    function.restype = None
    arena = (ctypes.c_double * 4)()
    length = ctypes.c_int64(0)
    status = ctypes.c_int32(-1)
    assert artifact.entrypoint == "planned_control"
    # Libraries export both the typed Fortran entry and its packed-pointer
    # ABI adapter. The C file owns that adapter and has no executable main.
    from src.compiler.fortran_c_shell import emit_fortran_packed_library_source
    expected_shim, packed_symbol = emit_fortran_packed_library_source(entry)
    assert artifact.c_source_path.read_text(encoding="utf-8") == expected_shim
    assert getattr(library, packed_symbol) is not None
    extent_parameters = tuple(
        parameter for parameter in entry.parameters
        if parameter.role == "extent"
    )
    assert extent_parameters[0].name == "extent_1"
    # Extents are runtime ABI values for a library.  The loop has one trip-
    # count extent and the retained four-element arena supplies every dynamic
    # dimension required by the caller and its linked sequence helper.
    extent_arguments = tuple(
        1 if parameter.name == "extent_1" else 4
        for parameter in extent_parameters
    )
    function(
        *extent_arguments,
        arena,
        ctypes.byref(length),
        4,
        ctypes.byref(status),
        7.5,
    )
    assert length.value == 4
    assert status.value == 1
    assert list(arena) == [7.5, 7.5, 7.5, 7.5]


def test_retained_loop_set_add_keeps_unique_scan_and_extend_inherits_it(
    tmp_path,
):
    add_source = (
        "def root(v: int) -> int:\n"
        "    seen = set()\n"
        "    for i in range(4):\n"
        "        seen.add(v + i % 2)\n"
        "    return len(seen)\n"
    )
    _assert_native_matches_python(add_source, 3, tmp_path / "add")
    extend_source = (
        "def root(v: int) -> int:\n"
        "    seen = set()\n"
        "    for i in range(4):\n"
        "        seen.add(v + i % 2)\n"
        "    seen.update([v, v + 5, v + 5])\n"
        "    return len(seen) * 100 + (v + 5 in seen)\n"
    )
    _assert_native_matches_python(extend_source, 3, tmp_path / "extend")


@pytest.mark.parametrize("construction", [
    "    values = [10 + i if i < n else 30 + i for i in (1, 2, 3)]\n",
    "    values: list[int] = []\n"
    "    values.extend(10 + i if i < n else 30 + i for i in (1, 2, 3))\n",
])
def test_unrolled_comprehension_evaluates_each_conditional_natively(tmp_path, construction):
    source = (
        "def root(n: int) -> int:\n"
        + construction
        + "    return values[0] * 10000 + values[1] * 100 + values[2]\n"
    )
    _assert_native_matches_python(source, 2, tmp_path)


def test_generator_extend_carries_row_type_through_an_unannotated_return(tmp_path):
    source = (
        "def collect(n: int):\n"
        "    values = []\n"
        "    values.extend(float(10 + i) if i < n else float(30 + i) for i in (1, 2, 3))\n"
        "    return values\n"
        "def root(n: int) -> float:\n"
        "    values = collect(n)\n"
        "    return values[0] * 10000 + values[1] * 100 + values[2]\n"
    )
    _assert_native_matches_python(source, 2, tmp_path)


def test_retained_loop_owns_each_unrolled_generator_arm(tmp_path):
    source = (
        "def root(n: int) -> int:\n"
        "    values: list[int] = []\n"
        "    for base in (0, 50):\n"
        "        values.extend(base + (10 + i if i < n else 30 + i) for i in (1, 2))\n"
        "    return values[0] * 1000000 + values[1] * 10000 + values[2] * 100 + values[3]\n"
    )
    _assert_native_matches_python(source, 2, tmp_path)


@pytest.mark.parametrize("fallback", [0.0, 2.0])
def test_unrolling_retires_previously_folded_comprehension_guard(tmp_path, fallback):
    source = (
        "FIELDS = ('missing_a', 'missing_b', 'missing_c')\n"
        "class Stack:\n"
        "    value: float\n"
        "    def __init__(self, value: float) -> None:\n"
        "        self.value = value\n"
        "def make_stack(x: float):\n"
        "    return Stack(x)\n"
        "def root(x: float) -> float:\n"
        "    stack = make_stack(x)\n"
        f"    values = [float(getattr(stack, name, {fallback}) or 0.0) for name in FIELDS]\n"
        "    return x + len(values) * 1000.0 + values[0] * 100.0 + values[1] * 10.0 + values[2]\n"
    )
    _assert_native_matches_python(source, -3.0, tmp_path)


@pytest.mark.parametrize("value", [-3.0, 0.0])
def test_unrolled_attribute_names_choose_present_field_or_fallback(tmp_path, value):
    source = (
        "FIELDS = ('value', 'missing')\n"
        "class Stack:\n"
        "    value: float\n"
        "    def __init__(self, value: float) -> None:\n"
        "        self.value = value\n"
        "def make_stack(x: float):\n"
        "    return Stack(x)\n"
        "def root(x: float) -> float:\n"
        "    stack = make_stack(x)\n"
        "    values = [float(getattr(stack, name, 2.0) or 7.0) for name in FIELDS]\n"
        "    return values[0] * 100.0 + values[1]\n"
    )
    _assert_native_matches_python(source, value, tmp_path)


def test_retained_generator_extend_is_typed_shortfall_not_opaque_or_fallback():
    program = _loop_with_mutation(ControlSequenceMutation(
        sequence_value_id=40,
        operator="extend",
        argument_value_ids=(41,),
        effect_node_id=42,
        policy="duplicates",
        argument_kind="generator",
    ))
    _module, shortfalls, _ = lower_control_sections_to_ssa(
        program,
        identity_table={"items": (40,), "generated": (41,)},
    )

    assert len(shortfalls) == 1
    assert shortfalls[0].domain == "ssa-sequence"
    assert "iterator contract" in shortfalls[0].reason


def test_filtered_eager_comprehension_requires_compact_materialization():
    program = _loop_with_mutation(ControlSequenceMutation(
        sequence_value_id=50,
        operator="extend",
        argument_value_ids=(51,),
        effect_node_id=52,
        policy="duplicates",
        argument_kind="filtered_sequence",
    ))
    _module, shortfalls, _ = lower_control_sections_to_ssa(
        program,
        identity_table={"items": (50,), "comprehension": (51,)},
    )

    assert len(shortfalls) == 1
    assert "predicated compact materialization" in shortfalls[0].reason


def test_empty_aggregate_const_becomes_explicit_sequence_arena_argument(
    tmp_path,
):
    source = (
        "def total(xs, n: int) -> int:\n"
        "    return len(xs) + n\n"
        "def root(n: int) -> int:\n"
        "    return total([], n) + total((), n)\n"
    )
    _assert_native_matches_python(source, 3, tmp_path)


def test_initialized_literal_table_replaces_structural_dict_with_frame_arena():
    arena = SSAValue(60, "int64")
    index = SSAValue(70, "int64")
    address = SSAValue(71, "ptr")
    value = SSAValue(72, "int64")
    function = Function(
        "literal_table",
        [],
        {"entry": BasicBlock("entry", [
            Instr("Const", [], arena, attributes={"value": {"i32": 127}}),
            Instr("Const", [], index, attributes={"value": 0}),
            Instr(
                "GetElementPtr", [arena, index], address,
                attributes={"binding": "ssa_sequence_literal_table"},
            ),
            Instr("Const", [], value, attributes={"value": 127}),
            Instr(
                "Store", [value, address], None,
                attributes={"binding": "ssa_sequence_literal_table"},
            ),
            Instr("Ret", [], None),
        ])},
    )
    descriptor = _sequence(60, 60, key_columns=(0,))

    lower_sequence_aggregate_constants(
        {function.name: function},
        {function.name: SSASequenceTable({60: descriptor})},
    )

    assert not any(
        instruction.op == "Const"
        and isinstance(instruction.attributes.get("value"), dict)
        for instruction in function.blocks["entry"].instrs
    )
    assert [argument.id for argument in function.args] == [60]
    assert function.args[0].accounting == {
        "sequence_arena": True,
        "compile_time_initialized": True,
    }
    assert function.metadata["sequence_aggregate_inputs"] == (60,)


def test_sequence_return_surface_correlates_output_with_storage_descriptor():
    arena = SSAValue(60, "int64", (8,))
    length = SSAValue(61, "int64", (1,))
    capacity = SSAValue(62, "int64")
    function = Function(
        "return_bytes",
        [arena, length, capacity],
        {"entry": BasicBlock("entry", [Instr("Ret", [arena], None)])},
        metadata={
            "extraction_materializations": ({
                "source_sequence_id": 60,
                "extraction_identity": "builtins.bytes",
                "lowering": "immutable-local-sequence-view",
            },),
        },
    )
    descriptor = _sequence(60, 60)
    module = IRModule(
        {function.name: function},
        sequence_tables={
            function.name: SSASequenceTable({60: descriptor})
        },
    )

    emitted = emit_module(
        module,
        name="sequence_return_probe",
        outputs={function.name: (arena,)},
        extra_roots=(function.name,),
    )

    assert emitted.complete, [item.format() for item in emitted.shortfalls]
    assert emitted.api.metadata["sequence_output_surfaces"] == {
        function.name: [{
            "output_index": 0,
            "sequence_id": 60,
            "materialization_identity": "builtins.bytes",
        }]
    }
    assert emitted.api.metadata["sequence_runtime_bindings"] == {
        function.name: [{
            "sequence_id": 60,
            "column_parameters": ["t60"],
            "column_shapes": [[]],
            "local_column_value_ids": [],
            "length_parameter": "t61",
            "capacity_parameter": "t62",
            "status_parameter": None,
            "extent_parameters": {
                "extent_1": "unit",
                "extent_8": "capacity",
            },
            "status_values": {},
        }]
    }


def test_non_sequence_empty_literal_is_not_removed():
    value = SSAValue(70)
    function = Function(
        "ordinary_literal",
        [],
        {"entry": BasicBlock("entry", [
            Instr("Const", [], value, attributes={"value": []}),
        ])},
    )

    lower_sequence_aggregate_constants({function.name: function}, {})

    assert function.blocks["entry"].instrs[0].attributes["value"] == []


def test_record_table_groups_sequence_storage_without_object_handle():
    function = Function(
        "graph_record_probe",
        [SSAValue(80), SSAValue(81, dtype="int", shape=(1,)), SSAValue(82, dtype="int")],
        {"entry": BasicBlock("entry", [Instr("Ret", [], None)])},
    )
    sequence = SSASequenceDescriptor(
        sequence_id=80,
        column_value_ids=(80,),
        length_address_id=81,
        capacity_value_id=82,
        column_dtypes=("int64",),
    )
    record = SSARecordDescriptor(
        90,
        "networkx.DiGraph",
        fields=(SSARecordFieldDescriptor(
            "_node",
            SSARecordFieldStorage.SEQUENCE,
            value_ids=(80, 81, 82),
            sequence_id=80,
        ),),
    )
    module = IRModule(
        {function.name: function},
        sequence_tables={function.name: SSASequenceTable({80: sequence})},
        record_tables={function.name: SSARecordTable({90: record})},
    )
    emitted = emit_module(module, name="graph_record_probe", extra_roots=(function.name,))
    assert emitted.complete
    assert emitted.api.metadata["record_table_schema"] == (
        "turing.repository-ssa-record-table.v1"
    )
    assert emitted.api.metadata["record_tables"][function.name] == [
        record.to_mapping()
    ]
    # A record field is a correlation to the actual sequence arenas, never a
    # runtime object/handler token.
    assert record.fields[0].value_ids == (80, 81, 82)


def test_record_table_rejects_storage_references_absent_from_function():
    function = Function(
        "broken_record_probe",
        [],
        {"entry": BasicBlock("entry", [Instr("Ret", [], None)])},
    )
    record = SSARecordDescriptor(
        90,
        "networkx.DiGraph",
        fields=(SSARecordFieldDescriptor(
            "_node",
            SSARecordFieldStorage.SEQUENCE,
            value_ids=(80,),
            sequence_id=80,
        ),),
    )
    module = IRModule(
        {function.name: function},
        record_tables={function.name: SSARecordTable({90: record})},
    )
    with pytest.raises(FortranEmissionError, match="absent SSA values.*80"):
        emit_module(module, name="broken_record_probe", extra_roots=(function.name,))


def test_retained_field_sequence_populates_typed_record_from_lowered_storage(
    tmp_path,
):
    source = (
        "from dataclasses import dataclass, field\n"
        "@dataclass\n"
        "class Accumulator:\n"
        "    items: list = field(default_factory=list)\n"
        "def root(v: int) -> int:\n"
        "    acc = Accumulator()\n"
        "    for i in range(4):\n"
        "        acc.items.append(v + i)\n"
        "    return len(acc.items) * 100 + acc.items[3]\n"
    )
    _assert_native_matches_python(source, 3, tmp_path)


def test_declared_array_receiver_refines_raw_span_before_method_linking(tmp_path):
    _assert_native_feeds_match_python("""
from array import array


class Vocabulary:
    def __init__(self):
        self.exact_begin = array("Q")

    def inspect(self):
        return len(self.exact_begin)

    def relay(self):
        return self.inspect()


def root(n: int):
    vocabulary = Vocabulary()
    vocabulary.exact_begin.append(n)
    vocabulary.exact_begin.append(9223372036854775808)
    return vocabulary.relay()
""", {"n": 3}, tmp_path)


def test_empty_dict_constructor_keeps_accepted_receiver_table_roles(tmp_path):
    _assert_native_feeds_match_python("""
class Index:
    def __init__(self):
        self._candidates = {}

    def batch(self, a: int, b: int, c: int, d: int, token: int):
        self._candidates.setdefault((a, b, c, d), []).append(token)
        return len(self._candidates)


def root(a: int, b: int, c: int, d: int, token: int):
    index = Index()
    return index.batch(a, b, c, d, token)
""", {"a": 1, "b": 2, "c": 3, "d": 4, "token": 5}, tmp_path)


def test_guarded_array_lengths_and_append_keep_one_resident_sequence():
    from src.compiler.identity_concordance import concordance_report

    source = (
        Path(__file__).parent / "record_view_corpus"
        / "c632_guarded_record_length.py"
    ).read_text(encoding="utf-8")
    module, _outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="guarded_array_lengths",
        extraction_contract=(Path(__file__).resolve().parents[1]
                             / "extraction_contracts" / "program_extraction.yaml"),
        progress=lambda _message: None, progress_bars=False,
    )
    function = next(function for function in module.functions.values()
                    if "__add__specialized" in function.name
                    and "__planned_region_" not in function.name
                    and "__ssa_sequence_" not in function.name)
    instructions = [instruction for block in function.blocks.values()
                    for instruction in block.instrs]
    lengths = [instruction for instruction in instructions
               if instruction.attributes.get("binding") == "ssa_sequence_length_value"]
    assert len(lengths) == 3
    addresses = {instruction.res.id: instruction.args[0].id
                 for instruction in instructions
                 if instruction.attributes.get("binding") == "ssa_sequence_length_address"}
    assert len({addresses[instruction.args[0].id] for instruction in lengths}) == 1
    append = next(instruction for instruction in instructions
                  if instruction.attributes.get("ssa_sequence_operation") == "append")
    assert append.args[-1].dtype == "uint8"
    assert any(instruction.op == "Cast" and instruction.res.dtype == "uint8"
               and instruction.attributes.get("binding") == "ssa_sequence_uint8_range"
               for instruction in instructions)
    report = concordance_report(module)
    assert "0 finding(s)" in report, report


def test_readonly_forwarding_keeps_typed_mutable_sequence_owner():
    from dataclasses import replace

    source = (
        Path(__file__).parent / "record_view_corpus"
        / "c628_dict_readonly_forwarding.py"
    ).read_text(encoding="utf-8")
    module, _outputs, _exports = lower_ast_source_to_ssa(
        source, "root", name="dict_readonly_forwarding",
        extraction_contract=(
            Path(__file__).resolve().parents[1]
            / "extraction_contracts" / "program_extraction.yaml"
        ),
        progress=lambda _message: None, progress_bars=False,
    )
    batch = next(name for name in module.functions if "__batch__" in name)
    field = next(
        field for record in module.record_tables[batch].records.values()
        for field in record.fields
        if field.storage_identity == "Index._candidates"
    )
    table = module.sequence_tables[batch]
    owner = table.by_id(field.sequence_id)
    assert owner.column_dtypes == ("int64",) * 4 + ("unknown",)
    assert owner.writable
    assert owner.status_address_id is not None
    assert owner.child_table_pool is not None
    history = module.metadata["identity_book"].page(
        "sequence_descriptor"
    ).history((table.owner, owner.sequence_id))
    original = history[0][1]
    assert original.column_dtypes == (
        "unknown", "int64", "unknown", "unknown", "unknown",
    )
    assert replace(original, column_dtypes=owner.column_dtypes) == owner
    relay = next(name for name in module.functions if "__relay__" in name)
    forwarded_field = next(
        field for record in module.record_tables[relay].records.values()
        for field in record.fields
        if field.storage_identity == "Index._candidates"
    )
    forwarded = module.sequence_tables[relay].by_id(
        forwarded_field.sequence_id
    )
    assert forwarded.column_dtypes == owner.column_dtypes
    assert not forwarded.writable
    assert forwarded.status_address_id is None


def test_array_u32_receiver_column_keeps_authored_dtype_before_append(tmp_path):
    # 4_000_000_000 + i exceeds int32: a column that lost its uint32 element
    # type would read back a different value.
    _assert_native_feeds_match_python("""
from array import array


class Vocabulary:
    def __init__(self):
        self.exact_atoms = array("I")

    def put(self, n: int):
        for i in range(n):
            self.exact_atoms.append(4000000000 + i)
        return self.exact_atoms[n - 1]


def root(n: int):
    vocabulary = Vocabulary()
    return vocabulary.put(n)
""", {"n": 5}, tmp_path)


def test_static_program_reference_is_typed_ssa_and_native_handle_storage(tmp_path):
    _assert_native_feeds_match_python("""
class Tape:
    pass


TAPE = Tape()


class AbstractTensor:
    def __init__(self, gain: float):
        self._tape = TAPE
        self.gain = gain


def root(g: float):
    tensor = AbstractTensor(g)
    return tensor.gain
""", {"g": 2.5}, tmp_path)


def test_declared_reference_read_never_requires_scalar_dtype():
    module, shortfalls, _ = lower_control_sections_to_ssa(
        ControlProgram(SequenceBlock(())),
        identity_table={"self": (5,), "result": (11,)},
        function_outputs=("result",),
        self_value_id=5,
        receiver_parameter="self",
        field_ops=(("read", 11, 0),),
        field_count=1,
        field_names=("last_metrics",),
        record_identity="State",
        record_field_contracts={
            "last_metrics": {
                "storage": "reference", "mutable": False, "optional": True,
            },
        },
    )

    assert shortfalls == ()
    function = module.functions["planned_control"]
    load = next(
        instruction
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == "Load"
    )
    assert load.res.dtype == "opaque_ref"
    field = module.record_tables["planned_control"].records[5].fields[0]
    assert field.storage is SSARecordFieldStorage.REFERENCE
    assert field.dtype == "opaque_ref"
