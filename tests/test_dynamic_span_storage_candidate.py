"""A source Call result with a proved dynamic span is not a row payload."""

from dataclasses import replace

import pytest

from src.compiler.concordance_declarations import (
    CANONICAL_VALUE, INGESTION, INGEST_SOURCE, VALUE_TYPE_ABI,
    ValueTypeABIAlternative, ValueTypeABIFact,
)
from src.compiler.identity_concordance import (
    Derived, Mode, Novel, SHAPE_EDGE_PAGE, SHAPE_STATE_PAGE, begin_identity_book,
    end_identity_book, record_shape_transformation,
)
from src.compiler.precompile_to_ssa import _concordant_span_payload_exclusion


@pytest.mark.parametrize("poison", (
    None, "wrong_identity", "wrong_rank", "wrong_operation", "missing_state_link",
))
def test_linked_formal_span_cites_its_own_input_descriptor(poison):
    from src.compiler.fortran_c_shell import _bind_linked_span_sources

    book, token = begin_identity_book()
    try:
        scope = ("verified_reads", 6)
        shapes = ("verified_shape", 5)
        canonical, factory = (
            book.post(CANONICAL_VALUE, row, ("authored",), stage=INGESTION,
                      provenance=Novel(INGEST_SOURCE, ()), mode=Mode.CONCORD)
            for row in ((scope, 3), (("factory_reads", 15), 7))
        )
        state = ((), "int64", 1, "dynamic", None)
        edge = (
            shapes, 3, shapes, ("descriptor_root", 3),
            "graph_tensor_descriptor",
            "Indexed" if poison == "wrong_operation" else "input", "root",
        )
        if poison == "missing_state_link":
            # The descriptor and canonical-to-root link still match. Only
            # root-to-state provenance is absent.
            root = book.post(
                SHAPE_EDGE_PAGE, edge, (None, state), stage=INGESTION,
                provenance=Derived((canonical,)), mode=Mode.CONCORD,
            )
            book.post(
                SHAPE_STATE_PAGE, (shapes, 3), ("resolved", state, edge),
                stage=INGESTION, provenance=Novel(INGEST_SOURCE, ()),
                mode=Mode.CONCORD,
            )
            assert canonical in {source for source, _ in book.edges_into(root)}
        else:
            record_shape_transformation(
                shapes, ("descriptor_root", 3), shapes, 3,
                stage="graph_tensor_descriptor",
                operation="Indexed" if poison == "wrong_operation" else "input",
                role="root", source_state=None, target_state=state,
                source_cells=(factory if poison == "wrong_identity" else canonical,),
            )
        arm = ValueTypeABIAlternative(
            "AbstractTensor", "span", "int64", (),
            2 if poison == "wrong_rank" else 1, (), (factory,),
            metadata_state="dynamic",
        )
        bound = _bind_linked_span_sources(book, arm, canonical, shapes)
        assert factory in bound.source_cells
        if poison == "missing_state_link":
            assert bound.source_cells == arm.source_cells
        book.post(
            VALUE_TYPE_ABI, (scope, 3), ValueTypeABIFact((arm.identity,), (), (bound,)),
            stage=INGESTION, provenance=Derived(bound.source_cells), mode=Mode.CONCORD,
        )
        assert _concordant_span_payload_exclusion(book, scope, shapes, "verified", 3) is (
            poison is None
        )
    finally:
        end_identity_book(token)


def test_linked_factory_call_retains_both_callee_and_caller_span_sources():
    from src.common.tensors.compression.octet_lz import _tensor
    from src.compiler.concordance_declarations import CALLSITE_RETURN_SPECIALIZATION_PAGE
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.project_compilation_product import DEFAULT_PROJECT_EXTRACTION_CONTRACT

    module, _, _ = lower_ast_source_to_ssa(
        "def root(data: bytes, dictionary: bytes):\n"
        "    octets = _tensor(dictionary + data)\n"
        "    return octets[0]\n",
        "root", python_bindings={"_tensor": _tensor},
        extraction_contract=DEFAULT_PROJECT_EXTRACTION_CONTRACT, name="factory_span",
    )
    book = module.metadata["identity_book"]
    observed = []
    for row in book.page(VALUE_TYPE_ABI).rows():
        for arm in book.page(VALUE_TYPE_ABI).latest(row).physical_alternatives:
            for source in arm.source_cells:
                if source.page != CALLSITE_RETURN_SPECIALIZATION_PAGE:
                    continue
                shape_scope, _, value_id = source.row
                if shape_scope[0] != "root|shape" or value_id != row[1]:
                    continue
                assert _concordant_span_payload_exclusion(
                    book, row[0], shape_scope, "factory_span", value_id,
                )
                assert any(cell.page == CANONICAL_VALUE and cell.row != row
                           for cell in arm.source_cells)
                observed.append((arm.storage, arm.dtype, arm.rank))
    assert observed == [("span", "int64", 1)]


@pytest.mark.parametrize("poison", (
    None, "wrong_lexical", "wrong_shape", "arm_canonical", "arm_state",
    "direct_state", "record_arm", "unknown_dtype", "unknown_rank",
    "heterogeneous_arms",
))
def test_dynamic_call_span_uses_exact_selected_abi_and_shape_sources(poison):
    # This constructs the same authoritative row pattern observed for Run67
    # lz_encode Call93. The actual saved Run67 book was also checked against
    # this production reader; this test isolates each cause without copying
    # the 198 MB diagnostic artifact into the repository.
    book, token = begin_identity_book()
    try:
        lexical_scope = ("lz_reads", 5)
        shape_scope = ("lz_shape", 4)
        value_id = 93
        canonical = book.post(
            CANONICAL_VALUE, (lexical_scope, value_id), ("authored-call",),
            stage=INGESTION, provenance=Novel(INGEST_SOURCE, ()),
            mode=Mode.CONCORD,
        )
        state = ((), "int64", 1, "dynamic", None)
        record_shape_transformation(
            shape_scope, value_id, shape_scope, value_id,
            stage="graph_tensor_descriptor", operation="Call", role="result",
            source_state=state, target_state=state,
            source_cells=(canonical,),
        )
        state_cell = book.latest_ref(
            SHAPE_STATE_PAGE, (shape_scope, value_id),
        )
        assert state_cell is not None
        arm_sources = tuple(
            cell for cell in (canonical, state_cell)
            if not (
                (poison == "arm_canonical" and cell == canonical)
                or (poison == "arm_state" and cell == state_cell)
            )
        )
        arm = ValueTypeABIAlternative(
            "AbstractTensor",
            "record" if poison == "record_arm" else "span",
            "unknown" if poison == "unknown_dtype" else "int64",
            (), -1 if poison == "unknown_rank" else 1, (), arm_sources,
            metadata_state="dynamic",
        )
        arms = (arm,)
        alternatives = (arm.identity,)
        tags = ()
        if poison == "heterogeneous_arms":
            absent = ValueTypeABIAlternative(
                "builtins.NoneType", "none", "", (), 0, (), (canonical,),
            )
            arms += (absent,)
            alternatives += (absent.identity,)
            tags = ((arm.identity, 0), (absent.identity, 1))
        book.post(
            VALUE_TYPE_ABI, (lexical_scope, value_id),
            ValueTypeABIFact(alternatives, tags, arms),
            stage=INGESTION,
            provenance=Derived((canonical,) if poison == "direct_state"
                               else (canonical, state_cell)),
            mode=Mode.CONCORD,
        )
        query_lexical = ("foreign_reads", 5) if poison == "wrong_lexical" else lexical_scope
        query_shape = ("foreign_shape", 4) if poison == "wrong_shape" else shape_scope
        assert _concordant_span_payload_exclusion(
            book, query_lexical, query_shape, "lz_plan", value_id,
        ) is (poison is None)
        assert not _concordant_span_payload_exclusion(
            book, lexical_scope, shape_scope, "lz_plan", value_id - 1,
        )
    finally:
        end_identity_book(token)
