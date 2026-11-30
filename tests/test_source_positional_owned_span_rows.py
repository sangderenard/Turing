"""Authored positional tensor rows keep their copy and selection receipts."""
from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.compiler import source_owned_child_read_phase
from src.compiler.concordance_declarations import (
    CONTROL_PROGRAM, CONTROL_VALUE_BINDING, SHELL, TENSOR_HEAP_RELEASE_BINDING,
    TENSOR_SHAPE_CONCORDANCE, TENSOR_SOURCE_OWNED_RETURN, BindingKind,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable, identity_book
from src.compiler.ssa_c_backend import emit_ssa_module_to_c
from src.compiler.source_sequence_child_lifetime import positional_child_tensor_geometry
from src.compiler.source_sequence_lifetime import sequence_lifetime_findings
from src.compiler.ssa_record_return_state import function_scope_of
from src.compiler.tensor_ssa_lowering import positional_span_consumer_evidence


SOURCE = """
def make(count: int) -> tuple[AbstractTensor, AbstractTensor]:
    return AbstractTensor.arange(count).to_dtype('float64'), AbstractTensor.arange(count + 2).to_dtype('float64')

def root(count: int):
    addends = _OFFSETS
    rows = [make(count + offset) for offset in addends]
    total = 0.0
    for (left, right), offset in zip(rows, addends):
        total = total + 10 * len(left) + len(right) + offset
    return total
"""


@pytest.mark.parametrize("offsets", [(0,), (0, 1)], ids=["one-row", "two-rows"])
def test_authored_positional_pool_geometry(offsets, tmp_path, monkeypatch):
    reads = []
    read_phase = source_owned_child_read_phase.owned_child_read_phase_sources

    def retain_read_phase(*args, **kwargs):
        proof = read_phase(*args, **kwargs)
        if kwargs.get("positional_target_ids"):
            reads.append((args, kwargs, proof))
        return proof

    monkeypatch.setattr(
        source_owned_child_read_phase, "owned_child_read_phase_sources", retain_read_phase,
    )
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [],
        "values": [{
            "function": "root", "parameter": "count", "storage": "scalar",
            "dtype": "int64", "rank": 0, "shape": [], "python_type": "builtins.int",
        }],
    })
    module, _, (export,) = lower_ast_source_to_ssa(
        SOURCE, "root", name="source_positional_pool",
        python_bindings={"AbstractTensor": AbstractTensor, "_OFFSETS": offsets},
        extraction_contract=contract, tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    assert CorrelationTable.build(module).findings(module) == []
    by_target = {args[-1]: (args, kwargs) for args, kwargs, _ in reads}
    assert len(by_target) == 2 and all(proof for _, _, proof in reads)
    for args, kwargs in by_target.values():
        targets = kwargs["positional_target_ids"]
        assert read_phase(*args, positional_target_ids=targets[::-1]) is None
        source_book, scope, *_ = args
        latest = type(source_book).latest_ref
        with monkeypatch.context() as damage:
            def without_program(self, page, row, *extra, **options):
                if self is source_book and page == CONTROL_PROGRAM and row == (scope, SHELL):
                    return None
                return latest(self, page, row, *extra, **options)
            damage.setattr(type(source_book), "latest_ref", without_program)
            assert read_phase(*args, **kwargs) is None

    function = module.functions[export]
    book = identity_book(module)
    contracts = tuple(
        book.latest_ref(TENSOR_SHAPE_CONCORDANCE, row)
        for row in book.page(TENSOR_SHAPE_CONCORDANCE).scope_rows(function_scope_of(function))
        if book.page(TENSOR_SHAPE_CONCORDANCE).latest(row).get("source") == "control-positional-tensor-lookup"
    )
    assert len(contracts) == 2
    geometries = tuple(positional_child_tensor_geometry(module, function, contract)
                       for contract in contracts)
    assert all(geometries)
    assert set(geometries[0][0]).isdisjoint(geometries[1][0])
    definitions = {op.res.id: op for block in function.blocks.values()
                   for op in block.instrs if op.res is not None}
    shape_reads = tuple(next(instruction for block in function.blocks.values()
                             for instruction in block.instrs
                             if instruction.res is not None and instruction.res.id == values[1])
                        for values, _ in geometries)
    for ordinal, contract in enumerate(contracts):
        restored = book.page(CONTROL_VALUE_BINDING).latest(contract.row)
        assert restored.kind is BindingKind.RESTORED
        assert restored.ssa_value.row[-1] != geometries[ordinal][0][0]
        original_shape = shape_reads[ordinal].args[0]
        try:
            shape_reads[ordinal].args[0] = shape_reads[1 - ordinal].args[0]
            assert positional_child_tensor_geometry(module, function, contract) is None
            assert any(finding.kind == "positional-child-geometry"
                       for finding in sequence_lifetime_findings(module))
        finally:
            shape_reads[ordinal].args[0] = original_shape
        data = definitions[geometries[ordinal][0][0]]
        offset = definitions[data.args[1].id]
        handle = definitions[offset.args[0].id]
        address = definitions[handle.args[0].id]
        induction = address.args[1]
        other_row = next(op.res for op in function.blocks["entry"].instrs
                         if op.op == "Const" and op.res.dtype == induction.dtype
                         and op.attributes.get("value") == 0)
        assert other_row.id != induction.id
        try:
            address.args[1] = other_row
            assert positional_child_tensor_geometry(module, function, contract) is None
            assert any(finding.kind == "positional-child-geometry"
                       for finding in sequence_lifetime_findings(module))
        finally:
            address.args[1] = induction
        control_sources = [cell for cell, _ in book.edges_into(contract) if cell.page == CONTROL_PROGRAM]
        program, = control_sources
        page_latest = type(book).latest_ref
        with monkeypatch.context() as damage:
            def missing_read_program(self, page, row, *extra, **options):
                if self is book and page == program.page and row == program.row:
                    return None
                return page_latest(self, page, row, *extra, **options)
            damage.setattr(type(book), "latest_ref", missing_read_program)
            assert positional_child_tensor_geometry(module, function, contract) is None
    copies = [op for block in function.blocks.values() for op in block.instrs
              if "ssa_positional_span_sources" in op.attributes]
    assert len(copies) == len(offsets)
    for call in copies:
        control, receipts = call.attributes["ssa_positional_span_sources"]
        first = receipts[0]
        own = book.page(TENSOR_SOURCE_OWNED_RETURN).cell(first.row, first.column)
        payload = call.args[-4:]
        prove = positional_span_consumer_evidence
        assert prove(module, function, call, own[4], own[3], book=book)
        assert prove(module, function, call, own[4], own[3] + 1, book=book) is None
        try:
            call.args[-4:] = [payload[0], payload[3], payload[2], payload[1]]
            assert prove(module, function, call, own[4], own[3], book=book) is None
            call.args[-4:] = [*payload[2:], *payload[:2]]
            call.attributes["ssa_positional_span_sources"] = (control, receipts[::-1])
            assert prove(module, function, call, own[4], own[3], book=book) is None
        finally:
            call.args[-4:] = payload
            call.attributes["ssa_positional_span_sources"] = (control, receipts)

    releases = book.page(TENSOR_HEAP_RELEASE_BINDING)
    owner_rows = [row for row in releases.rows() if row[1] == export]
    assert len(owner_rows) == 2 * len(offsets)
    for row in owner_rows:
        cell = book.latest_ref(TENSOR_HEAP_RELEASE_BINDING, row)
        fact = releases.cell(cell.row, cell.column)
        assert fact[2] == "loop_exit"
        read = type(releases).cell
        with monkeypatch.context() as damage:
            def wrong_phase(self, row, column):
                if self is releases and (row, column) == (cell.row, cell.column):
                    return (*fact[:2], "entry")
                return read(self, row, column)
            damage.setattr(type(releases), "cell", wrong_phase)
            assert CorrelationTable._tensor_heap_release_binding_findings(module)

    artifact = emit_ssa_module_to_c(module, export)
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path)
    port = dict(function.metadata["parameter_names"])["count"]
    output, = (value.id for block in function.blocks.values() for op in block.instrs
               if op.op == "Ret" for value in op.args)
    for count in (0, 1, 2, 3, 7):
        execution = artifact.prepare_execution({port: np.asarray(count, dtype="int64")})
        expected = sum(10 * len(range(count + off)) + len(range(count + off + 2)) + off
                       for off in offsets)
        assert np.asarray(execution.run().buffers[output]).item() == expected
