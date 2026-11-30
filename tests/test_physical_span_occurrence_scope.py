"""Borrowed physical span formals keep the physical symbol and exact SSA scope."""
from src.compiler.concordance_declarations import (
    CANONICAL_VALUE, FORMAL_ACTUAL_OCCURRENCE, FRAME_BINDING, INGESTION,
    INGEST_SOURCE, SSA_BLOCK, SSA_VALUE, SSABlockKind, SSAValueFact,
    SSAValueOrigin, VALUE_TYPE_ABI, ValueTypeABIAlternative, ValueTypeABIFact,
)
from src.compiler.identity_concordance import Derived, Mode, Novel, begin_identity_book, end_identity_book
from src.compiler.source_evidence_resolver import (
    PhysicalLayoutEvidence, UnresolvedSourceDemand, require_physical_layout,
)


def test_specialized_span_follows_only_its_exact_caller_occurrence():
    book, token = begin_identity_book()
    try:
        caller_scope, child_scope = "root@control:0", "encode@control:0"
        source = book.post(
            CANONICAL_VALUE, (caller_scope, 0), ("data",), stage=INGESTION,
            provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD,
        )
        abi = book.post(
            VALUE_TYPE_ABI, source.row, ValueTypeABIFact(("builtins.bytes",), (), (
                ValueTypeABIAlternative("builtins.bytes", "span", "int64", (1,), 1,
                                        (("primitive_class_abi", "bytes"),), (source,)),
            )), stage=INGESTION, provenance=Derived((source,)), mode=Mode.CONCORD,
        )
        span = SSAValueFact("int64", (1,), SSAValueOrigin.MINTED, physical_dtype="int64",
                            storage="span", rank=1)
        actual = book.post(SSA_VALUE, (caller_scope, 101), span, stage=FRAME_BINDING,
                           provenance=Derived((abi,)), mode=Mode.CONCORD)
        book.post(SSA_VALUE, (child_scope, 201), span, stage=FRAME_BINDING,
                  provenance=Derived((actual,)), mode=Mode.CONCORD)
        def block(scope, symbol):
            return book.post(SSA_BLOCK, (scope, symbol, "entry"), SSABlockKind.ENTRY,
                             stage=FRAME_BINDING, provenance=Derived((source,)), mode=Mode.CONCORD)

        caller_block = block(caller_scope, "root")
        child_block = block(child_scope, "encode")
        sibling_block = block(child_scope, "encode_region")
        occurrence = book.post(
            FORMAL_ACTUAL_OCCURRENCE, ("encode", 201, "root", "entry", 4, 2, caller_scope), 101,
            stage=FRAME_BINDING, provenance=Derived((actual,)), mode=Mode.CONCORD,
        )
        clock = tuple(book.clock)
        def resolve(bridge):
            return require_physical_layout(child_scope, 201, book=book, function_block=bridge)

        layout = resolve(child_block)
        assert isinstance(layout, PhysicalLayoutEvidence)
        assert (layout.physical_dtype, layout.storage, layout.rank, layout.shape) == ("int64", "span", 1, (1,))
        assert {child_block, occurrence, actual, abi} <= set(layout.proof_cells)
        for wrong in (caller_block, sibling_block, None):
            assert isinstance(resolve(wrong), UnresolvedSourceDemand)
        assert tuple(book.clock) == clock

        # A second, equally shaped actual is not the SSA value copied into this formal.
        other = book.post(SSA_VALUE, (caller_scope, 102), span, stage=FRAME_BINDING,
                          provenance=Derived((abi,)), mode=Mode.CONCORD)
        book.post(FORMAL_ACTUAL_OCCURRENCE, ("encode", 201, "root", "entry", 8, 2, caller_scope), 102,
                  stage=FRAME_BINDING, provenance=Derived((other,)), mode=Mode.CONCORD)
        assert isinstance(resolve(child_block), UnresolvedSourceDemand)
    finally:
        end_identity_book(token)
