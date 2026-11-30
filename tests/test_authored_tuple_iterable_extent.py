"""Immutable source tuple cardinality enters SSA as a proved scalar."""
import pytest

from src.compiler.concordance_declarations import (
    CONTROL_SSA, INGESTION, INGEST_SOURCE, SOURCE_LITERAL_VALUE, SSA_BLOCK,
    SSA_CONSTANT_MATERIALIZATION, SSA_VALUE, SSABlockKind, SSAValueFact,
    SSAValueOrigin,
)
from src.compiler.identity_concordance import (
    Derived, Mode, Novel, begin_identity_book, end_identity_book,
)
from src.compiler.precompile_to_ssa import _materialize_control_constants
from src.compiler.ssa_record_return_state import posted_ssa_value_fact
from src.compiler.tensor_ssa_lowering import _fold_literal_tuple_iterable_extent
from src.transmogrifier.ssa import BasicBlock, Function, Instr, SSAValue


@pytest.fixture
def authored_tuple_extent():
    book, token = begin_identity_book()
    try:
        literal = (2147483647, 2147483629)
        literal_cell = book.post(
            SOURCE_LITERAL_VALUE, ("authored", 1), literal,
            stage=INGESTION, provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD,
        )
        source, extent = SSAValue(19, None, (2,)), SSAValue(20, "int")
        call = Instr("Call", [source], extent, attributes={
            "binding": "iterable_extent", "tensor_operation": "extent",
            "extent_kind": "dim", "axis": 0, "source_value_id": source.id,
        })
        block = BasicBlock("entry", [call])
        function = Function("tuple_extent", [source], {"entry": block})
        for value in (source, extent):
            book.post(
                SSA_VALUE, (function.name, value.id),
                SSAValueFact(str(value.dtype), value.shape, SSAValueOrigin.ADOPTED_GRAPH_ID),
                stage=CONTROL_SSA, provenance=Derived((literal_cell,)), mode=Mode.CONCORD,
            )
        book.post(
            SSA_BLOCK, (function.name, function.name, block.name),
            SSABlockKind.ENTRY, stage=CONTROL_SSA,
            provenance=Derived((literal_cell,)), mode=Mode.CONCORD,
        )
        _materialize_control_constants(
            function, {source.id: literal}, value_dtypes={},
            constant_source_cells={source.id: (literal_cell,)},
        )
        yield book, function, block, call, literal_cell
    finally:
        end_identity_book(token)


def test_exact_immutable_tuple_extent_publishes_a_typed_scalar(authored_tuple_extent):
    book, function, block, call, literal = authored_tuple_extent
    replacement = _fold_literal_tuple_iterable_extent(function, block, call, book)
    assert replacement.op == "Const"
    assert replacement.args == []
    assert replacement.res is call.res
    assert replacement.attributes["value"] == 2
    fact = posted_ssa_value_fact(function, call.res.id, book=book)
    assert (fact.physical_dtype, fact.storage, fact.rank) == ("int64", "scalar", 0)
    cell = book.latest_ref(
        SSA_CONSTANT_MATERIALIZATION, (function.name, function.name, block.name, call.res.id),
    )
    assert literal in {cause for cause, _ in book.edges_into(cell)}


@pytest.mark.parametrize("damage", (
    "payload", "list_vector", "competing_vector", "nonliteral",
    "definition_after_use", "tensor_extent", "tensor_formal",
))
def test_tuple_extent_declines_unproved_inputs(authored_tuple_extent, damage):
    book, function, block, call, _literal = authored_tuple_extent
    definition = block.instrs[0]
    if damage == "payload":
        definition.attributes["value"] = (2147483647,)
    elif damage == "list_vector":
        definition.attributes["values"] = list(definition.attributes.pop("value"))
    elif damage == "competing_vector":
        definition.attributes["values"] = list(definition.attributes["value"])
    elif damage == "nonliteral":
        definition.op = "Load"
    elif damage == "definition_after_use":
        block.instrs[:] = [call, definition]
    elif damage == "tensor_extent":
        call.attributes.pop("binding")
    else:
        tensor = SSAValue(19, "int64", (2,))
        function.args.append(tensor)
        call.args[:] = [tensor]
        block.instrs.remove(definition)
    assert _fold_literal_tuple_iterable_extent(function, block, call, book) is None
    assert call.res.dtype == "int"
