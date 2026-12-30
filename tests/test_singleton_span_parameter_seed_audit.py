"""A call-only tensor seed keeps the exact authored span ABI on its SSA row."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.common.tensors.fused_ir import Meta
from src.compiler.concordance_declarations import (
    BindingFact, CANONICAL_VALUE, INGESTION, INGEST_SOURCE, NAME_BINDING,
    PLANNER_SPECIALIZATION_PAGE, SpecializationFact, SpecializationSource,
    SSA_VALUE, VALUE_TYPE_ABI,
    ValueTypeABIAlternative, ValueTypeABIFact,
)
from src.compiler.control_source import ControlProgram, SequenceBlock
from src.compiler.identity_concordance import (
    CorrelationTable, Derived, Mode, Novel, Ref,
    begin_identity_book, end_identity_book,
)
from src.compiler.precompile_to_ssa import lower_control_program_to_ssa
from src.compiler.ssa_record_return_state import function_scope_of


@pytest.mark.parametrize(
    ("abi_shape", "token"), (((), False), ((-1,), False), ((-1,), True)),
    ids=("empty", "dynamic", "specialized-string-token"),
)
def test_singleton_span_seed_refuses_erased_physical_fields(abi_shape, token, monkeypatch):
    book, book_token = begin_identity_book()
    try:
        lexical = ("seed_span_audit", 0)
        canonical = book.post(
            CANONICAL_VALUE, (lexical, 2), ("Input", "octets"),
            stage=INGESTION, provenance=Novel(INGEST_SOURCE, ()),
            mode=Mode.CONCORD,
        )
        if token:
            book.post(
                NAME_BINDING, (lexical, "octets", 0), BindingFact(2, True, (), ""),
                stage=INGESTION, provenance=Derived((canonical,)), mode=Mode.CONCORD,
            )
            book.post(
                PLANNER_SPECIALIZATION_PAGE, (lexical, "octets"),
                SpecializationFact("tetrahedron", SpecializationSource.LITERAL),
                stage=INGESTION, provenance=Derived((canonical,)), mode=Mode.REVISE,
            )
        arm = ValueTypeABIAlternative(
            "builtins.str" if token else "AbstractTensor", "span", "int64", abi_shape, 1,
            (("program_abi", "octets"),), (canonical,),
            metadata_state="dynamic",
        )
        abi_cell = book.post(
            VALUE_TYPE_ABI, (lexical, 2),
            ValueTypeABIFact((arm.identity,), ((arm.identity, 0),), (arm,)),
            stage=INGESTION, provenance=Derived((canonical,)),
            mode=Mode.CONCORD,
        )
        function, shortfalls = lower_control_program_to_ssa(
            ControlProgram(SequenceBlock(())),
            function_name="seed_span_audit", lexical_read_scope=lexical,
            value_name_histories={"octets": (2,)},
            parameter_names=("octets",),
            region_value_meta={2: Meta((), "int64")},
        )
        assert shortfalls == ()
        module = SimpleNamespace(
            functions={function.name: function},
            metadata={"identity_book": book},
        )
        findings = CorrelationTable._singleton_span_parameter_seed_findings
        assert findings(module) == []
        cell = book.latest_ref(SSA_VALUE, (function_scope_of(function), 2))
        original = book.page(SSA_VALUE).cell(cell.row, cell.column)
        assert (original.storage, original.rank) == (("scalar", 0) if token else ("span", 1))

        def check_corrupted_read(ref, replacement):
            page = book.page(ref.page)
            read = page.cell
            with monkeypatch.context() as changes:
                changes.setattr(page, "cell", lambda row, column:
                                replacement if (row, column) == (ref.row, ref.column) else read(row, column))
                assert [finding.kind for finding in findings(module)] == [
                    "singleton-span-parameter-seed-disagreement"]

        check_corrupted_read(cell, replace(original, physical_dtype=None, storage=None, rank=None))
        check_corrupted_read(cell, replace(original, shape=(2,)))
        recorded_abi = book.page(VALUE_TYPE_ABI).cell(
            abi_cell.row, abi_cell.column)
        check_corrupted_read(abi_cell, replace(
            recorded_abi, physical_alternatives=(replace(
                arm, source_cells=(Ref(CANONICAL_VALUE, (lexical, 999), 0),),
            ),),
        ))
    finally:
        end_identity_book(book_token)
