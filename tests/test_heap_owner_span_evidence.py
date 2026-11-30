"""The glyph append helper passes the descriptor's heap owner by address."""
from dataclasses import replace

import pytest

from src.compiler.concordance_declarations import (
    CANONICAL_VALUE, CELL_SET, DESCRIPTOR_CELL, FRAME_BINDING, INGEST_SOURCE,
    SEQUENCE_CONTRACT_CONCORDANCE, SEQUENCE_STORAGE_LIFETIME, SSA_VALUE,
    SSAValueFact, SSAValueOrigin, SequenceLifetimeKind, SequenceStorageLifetime,
)
from src.compiler.identity_concordance import Derived, Mode, Novel, begin_identity_book, end_identity_book
from src.compiler.source_evidence_resolver import PhysicalLayoutEvidence, UnresolvedSourceDemand, require_physical_layout


@pytest.mark.parametrize("damage", [None, "missing", "wrong_owner", "wrong_data", "ambiguous_data", "missing_edge", "wrong_contract"])
def test_pointer_span_requires_exact_published_heap_owner(damage):
    book, token = begin_identity_book()
    try:
        scope = "glyphs@control:0"

        def post(page, row, value, provenance, mode=Mode.CONCORD):
            return book.post(page, row, value, stage=FRAME_BINDING, provenance=provenance, mode=mode)

        source = post(CANONICAL_VALUE, (scope, 0), ("destination",), Novel(INGEST_SOURCE, ()))
        contract = post(SEQUENCE_CONTRACT_CONCORDANCE, ("glyphs", 0), ("dynamic",), Derived((source,)))
        data_fact = SSAValueFact("int64", (), SSAValueOrigin.MINTED, physical_dtype="int64")
        data_birth = post(SSA_VALUE, (scope, 0), data_fact, Derived((source,)))
        bundle = post(CELL_SET, (scope, 5), (data_birth.key, contract.key), Derived((data_birth, contract)))
        ptr = SSAValueFact("ptr", (1,), SSAValueOrigin.MINTED, physical_dtype="ptr")
        minted = post(SSA_VALUE, (scope, 11), ptr, Novel(DESCRIPTOR_CELL, (bundle,)))
        data = post(SSA_VALUE, data_birth.row, replace(data_fact, storage="span", rank=1, shape=(1,)),
                    Derived((data_birth, contract)), Mode.REVISE)
        revision_inputs = (minted, data, contract)
        if damage == "ambiguous_data":
            revision_inputs += (data_birth,)
        owner = post(SSA_VALUE, minted.row, replace(ptr, storage="span", rank=1),
                     Derived(revision_inputs), Mode.REVISE)
        length = post(SSA_VALUE, (scope, 12), data_fact, Derived((contract,)))
        capacity = post(SSA_VALUE, (scope, 13), data_fact, Derived((contract,)))
        if damage != "missing":
            declared_owner = minted if damage == "wrong_owner" else owner
            column = data_birth if damage in ("wrong_data", "ambiguous_data") else data
            declared_contract = (post(SEQUENCE_CONTRACT_CONCORDANCE, ("other", 0), ("dynamic",), Derived((source,)))
                                 if damage == "wrong_contract" else contract)
            role = SequenceStorageLifetime(SequenceLifetimeKind.BORROWED, source, declared_contract,
                                           (column,), length, capacity, declared_owner, ())
            causes = (source, declared_contract, column, length, capacity)
            if damage != "missing_edge":
                causes += (declared_owner,)
            lifetime = post(SEQUENCE_STORAGE_LIFETIME, (scope, 0), role, Derived(causes))
        layout = require_physical_layout(scope, 11, book=book)
        if damage is not None:
            assert isinstance(layout, UnresolvedSourceDemand)
        else:
            assert isinstance(layout, PhysicalLayoutEvidence)
            assert (layout.physical_dtype, layout.storage, layout.rank, layout.shape) == ("ptr", "span", 1, (1,))
            assert {minted, bundle, contract, lifetime, data} <= set(layout.proof_cells)
    finally:
        end_identity_book(token)
