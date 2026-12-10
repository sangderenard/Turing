"""An eager callee Add class reaches its exact authored call results."""

from pathlib import Path

from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler.concordance_declarations import (
    CANONICAL_VALUE, SEMANTIC_OUTPUT, SOURCE_ACTIVITY_SCOPE,
    SOURCE_CALL_RESULT_IDENTITY, SOURCE_VALUE_CLASS,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable
from src.compiler.source_bytes_concat_class import _class_matches_operand
from src.compiler.source_call_return_class import has_multiple_live_return_sites


def test_two_reached_bytes_returns_use_callee_output_class():
    source = """def encode(data: bytes) -> bytes:
    return bytes(data) + bytes(data)
def root(data: bytes) -> bytes:
    return encode(data) + encode(data)
"""
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1]
        / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [{
            "function": "root", "parameter": "data",
            "storage": "span", "dtype": "int64", "rank": 1,
            "python_type": "builtins.bytes",
        }],
        "records": {}, "bindings": [],
    })
    module, _outputs, _exports = lower_ast_source_to_ssa(
        source, "root", extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    book = module.metadata["identity_book"]
    assert CorrelationTable._source_eager_bytes_return_findings(module) == []
    assert CorrelationTable._source_bytes_concat_class_findings(module) == []
    reached = [
        book.latest_ref(SOURCE_CALL_RESULT_IDENTITY, row)
        for row in book.page(SOURCE_CALL_RESULT_IDENTITY).rows()
        if any(parent.page == SEMANTIC_OUTPUT
               for parent, _ in book.edges_into(
                   book.latest_ref(SOURCE_CALL_RESULT_IDENTITY, row)
               ))
    ]
    assert len(reached) == 2
    assert all(book.page(SOURCE_CALL_RESULT_IDENTITY).cell(
        cell.row, cell.column,
    )[1:] == ("builtins.bytes", 1) for cell in reached)
    assert all(book.page(SOURCE_VALUE_CLASS).latest(cell.row)[:2]
               == ("builtins.bytes", 1) for cell in reached)
    operands = []
    for result in reached:
        scope, call_id = result.row
        operand, = (
            parent for parent, _ in book.edges_into(result)
            if parent.page == CANONICAL_VALUE and parent.row[1] == call_id
            and book.page(SOURCE_ACTIVITY_SCOPE).latest((parent.row[0],)) == scope
        )
        operands.append(operand)
    for result, exact, sibling in zip(reached, operands, reversed(operands)):
        value_class = book.latest_ref(SOURCE_VALUE_CLASS, result.row)
        assert _class_matches_operand(book, value_class, exact)
        assert not _class_matches_operand(book, value_class, sibling)

    # A forged class result retains its call/address/return edges and must
    # still fail the exact result audit.
    from src.compiler.concordance_declarations import (
        INGESTION, INGESTION_VALUE, INGEST_SOURCE, REDUCTION, NodeFact,
    )
    from src.compiler.identity_concordance import Derived, Mode, Novel

    page = book.page(SOURCE_CALL_RESULT_IDENTITY)
    target = reached[0]
    original = page.cell(target.row, target.column)
    causes = tuple(parent for parent, _ in book.edges_into(target))
    # The forged class is a new source: the book refuses a revision from only
    # the unchanged sources of the previous result.
    forged_class = book.post(
        INGESTION_VALUE, (("ingestion:forged-result-class", 0), 0),
        NodeFact("Constant", "builtins.int", "value"), stage=INGESTION,
        provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD,
    )
    book.post(
        SOURCE_CALL_RESULT_IDENTITY, target.row,
        (original[0], "builtins.int", 1),
        stage=REDUCTION,
        provenance=Derived((*causes, forged_class)), mode=Mode.REVISE,
    )
    assert CorrelationTable._source_eager_bytes_return_findings(module)


def test_single_output_does_not_hide_another_authored_return():
    from src.compiler.concordance_declarations import (
        INGESTION, INGESTION_VALUE, INGEST_SOURCE, REDUCER_RETURN,
        RETURN_SITE_CONTAINER, RETURN_SITE_SLOT, RETURN_SITE_UNREACHABLE,
        ContainerKind, NodeFact,
    )
    from src.compiler.identity_concordance import (
        Derived, IdentityBook, Mode, Novel, Unresolved,
    )

    book = IdentityBook()
    scope = ("lexical_reads:probe.encode", 0)
    ingestion = ("ingestion:probe.encode", 0)
    # The source semantic output can name the trailing bytes expression even
    # when the earlier return has an unrelated class.
    for value_id, spelling in ((16, "bytes"), (18, "int")):
        value = book.post(
            INGESTION_VALUE, (ingestion, value_id),
            NodeFact("Constant", spelling, "value"), stage=INGESTION,
            provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD,
        )
        book.post(
            RETURN_SITE_CONTAINER, (scope, value), ContainerKind.VALUE,
            stage=REDUCER_RETURN, provenance=Derived((value,)),
            mode=Mode.CONCORD,
        )
        slot = book.post(
            RETURN_SITE_SLOT, (scope, value, 0), value,
            stage=REDUCER_RETURN, provenance=Derived((value,)),
            mode=Mode.CONCORD,
        )
        assert has_multiple_live_return_sites(book, scope) == (value_id == 18)

    book.post(
        RETURN_SITE_SLOT, slot.row, Unresolved(RETURN_SITE_UNREACHABLE, (slot,)),
        stage=REDUCER_RETURN, provenance=Derived((slot,)), mode=Mode.REVISE,
    )
    assert not has_multiple_live_return_sites(book, scope)
