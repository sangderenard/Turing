"""Reserve and append can both copy a descriptor directly from one mutation."""
import pytest

from src.compiler.concordance_declarations import (
    CANONICAL_VALUE, CONTROL_BLOCK, CONTROL_SSA, CONTROL_SSA_CONDITIONAL, FORMAL_ACTUAL_OCCURRENCE,
    FRAME_BINDING, INGEST_SOURCE, SSA_BLOCK, SSA_VALUE, VALUE_TYPE_ABI,
    ControlBlockFact, ControlBlockKind, SSABlockKind, SSAValueFact, SSAValueOrigin,
    ValueTypeABIAlternative, ValueTypeABIFact,
)
from src.compiler.identity_concordance import Derived, Mode, Novel, begin_identity_book, end_identity_book
from src.compiler.source_evidence_resolver import PhysicalLayoutEvidence, UnresolvedSourceDemand, require_physical_layout


# CONTROL_SSA: an unconditional append in the callee (corpus c376).
@pytest.mark.parametrize("stage", [CONTROL_SSA_CONDITIONAL, CONTROL_SSA])
@pytest.mark.parametrize("damage", [None, "other_control", "other_source", "unproved_parent",
                                    "not_helper", "missing_call", "wrong_grow_actual", "frame_stage"])
def test_nested_sequence_helper_binds_live_call_and_exact_common_source(damage, stage):
    book, token = begin_identity_book()
    try:
        def post(page, row, value, parents=(), stage=FRAME_BINDING):
            provenance = Derived(parents) if parents else Novel(INGEST_SOURCE, ())
            return book.post(page, row, value, stage=stage, provenance=provenance, mode=Mode.CONCORD)

        source = post(CANONICAL_VALUE, ("glyphs", 0), ("destination",))
        abi = post(VALUE_TYPE_ABI, source.row, ValueTypeABIFact(("builtins.bytes",), (), (
            ValueTypeABIAlternative("builtins.bytes", "span", "int64", (1,), 1,
                                    (("primitive_class_abi", "bytes"),), (source,)),
        )), (source,))
        span = SSAValueFact("int64", (1,), SSAValueOrigin.ADOPTED_GRAPH_ID, physical_dtype="int64",
                            storage="span", rank=1)
        parent = post(SSA_VALUE, ("glyphs", 11), span, (source if damage == "unproved_parent" else abi,))
        other_parent = post(SSA_VALUE, ("glyphs", 12), span, (abi,))
        mutation = ControlBlockKind.SEQUENCE_MUTATION
        def control(owner):
            return post(CONTROL_BLOCK, ("glyphs", mutation, owner), ControlBlockFact(
                mutation, None, (), (), (), None, ()), (owner,))

        trigger = control(source)
        append = post(SSA_VALUE, ("append", 11), span, (parent, trigger), stage)
        reserve = post(SSA_VALUE, ("reserve", 11), span,
                       (other_parent if damage == "other_source" else parent,
                        control(abi) if damage == "other_control" else trigger),
                       FRAME_BINDING if damage == "frame_stage" else stage)
        def block(symbol, label, kind):
            return post(SSA_BLOCK, (symbol, symbol, label), kind, (source,))

        block("glyphs", "entry", SSABlockKind.ENTRY)
        entry = block("reserve", "entry", SSABlockKind.SEQUENCE_HELPER)
        def occurrence(callee, caller, label, index, actual, edge):
            return post(FORMAL_ACTUAL_OCCURRENCE, (callee, 11, caller, label, index, 1, caller),
                        actual.row[1], (edge,))

        parent_call = occurrence("append", "glyphs", "entry", 0, parent, parent)
        calls = []
        for label, index in (("entry", 6), ("grow", 3)):
            kind = SSABlockKind.ENTRY if damage == "not_helper" and label == "grow" else SSABlockKind.SEQUENCE_HELPER
            block("append", label, kind)
            if damage != "missing_call":
                edge = reserve if damage == "wrong_grow_actual" and label == "grow" else append
                calls.append(occurrence("reserve", "append", label, index, append, edge))
        layout = require_physical_layout("reserve", 11, book=book, function_block=entry)
        if damage:
            assert isinstance(layout, UnresolvedSourceDemand)
        else:
            assert isinstance(layout, PhysicalLayoutEvidence)
            assert {trigger, parent_call, parent, abi, append, *calls} <= set(layout.proof_cells)
    finally:
        end_identity_book(token)
