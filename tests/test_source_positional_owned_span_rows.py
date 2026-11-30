"""Authored positional tensor rows keep their copy and selection receipts."""
from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.compiler import source_owned_child_read_phase
from src.compiler.concordance_declarations import (
    CONTROL_PROGRAM, CONTROL_VALUE_BINDING, SHELL, SSA_CONTROL_EDGE, TENSOR_HEAP_RELEASE_BINDING,
    SCALAR_INTEGER_WIDTH, SSA_VALUE, TENSOR_SHAPE_CONCORDANCE, TENSOR_SOURCE_OWNED_RETURN,
    BindingKind, IntegerWidthDecision,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable, identity_book
from src.compiler.ir_indexing import _selected_metadata_load_widths
from src.compiler.ssa_c_backend import emit_ssa_module_to_c
from src.compiler.source_sequence_child_lifetime import positional_child_tensor_geometry
from src.compiler.source_sequence_lifetime import sequence_lifetime_findings
from src.compiler.ssa_record_return_state import function_scope_of, posted_ssa_value_fact
from src.compiler.tensor_ssa_lowering import positional_span_consumer_evidence


SOURCE = """
def make(count: int) -> tuple[AbstractTensor, AbstractTensor]:
    return AbstractTensor.arange(count).to_dtype('float64'), AbstractTensor.arange(count + 2).to_dtype('float64')

def root(count: int):
    addends = _OFFSETS
    rows = [make(count + offset) for offset in addends]
    total = 0.0
    for (left, right), offset in zip(rows, _READ_OFFSETS):
        total = total + 10 * len(left) + len(right) + offset
    return total
"""


@pytest.mark.parametrize(
    ("offsets", "read_offsets"),
    [((0,), (0,)), ((0, 1), (0, 1)), ((0, 1), (5,)), ((0,), (5, 7))],
    ids=["one-row", "two-rows", "shorter-peer", "longer-peer"],
)
def test_authored_positional_pool_geometry(offsets, read_offsets, tmp_path, monkeypatch):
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
        python_bindings={
            "AbstractTensor": AbstractTensor, "_OFFSETS": offsets, "_READ_OFFSETS": read_offsets,
        },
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
    scope = function_scope_of(function)
    instructions = tuple(op for block in function.blocks.values() for op in block.instrs)
    metadata_widths = _selected_metadata_load_widths(book, scope, export, instructions)
    assert set(metadata_widths) == {value for geometry, _ in geometries for value in geometry[2:]}
    for value_id, proof in metadata_widths.items():
        ref = book.latest_ref(SCALAR_INTEGER_WIDTH, (scope, value_id))
        width = book.page(SCALAR_INTEGER_WIDTH).cell(ref.row, ref.column)
        assert width.decision is IntegerWidthDecision.KEPT_DECLARED
        assert width.dtype == "int32"
        assert set(proof) <= {parent for parent, _ in book.edges_into(ref)}
    for ordinal, (values, _) in enumerate(geometries):
        _, _, rank, count = values
        sibling_rank = geometries[1 - ordinal][0][2]
        for load, bad_address in (
            (definitions[rank], definitions[count].args[0]),
            (definitions[count], definitions[rank].args[0]),
            (definitions[rank], definitions[sibling_rank].args[0]),
        ):
            with monkeypatch.context() as damage:
                damage.setattr(load, "args", [bad_address])
                remaining = _selected_metadata_load_widths(book, scope, export, instructions)
                assert rank not in remaining and count not in remaining
                assert sibling_rank in remaining
        rank_address = definitions[definitions[rank].args[0].id]
        sibling_rank_address = definitions[definitions[sibling_rank].args[0].id]
        handle_address = definitions[definitions[rank_address.args[1].id].args[0].id]
        sibling_handle_address = definitions[
            definitions[sibling_rank_address.args[1].id].args[0].id
        ]
        handle_cell = book.latest_ref(SSA_VALUE, (scope, handle_address.res.id))
        sibling_handle_cell = book.latest_ref(SSA_VALUE, (scope, sibling_handle_address.res.id))
        mint_of = type(book).mint_of

        def crossed_handle_mint(self, cell):
            if self is book and cell == handle_cell:
                cell = sibling_handle_cell
            return mint_of(self, cell)

        with monkeypatch.context() as damage:
            damage.setattr(handle_address, "args", list(sibling_handle_address.args))
            damage.setattr(type(book), "mint_of", crossed_handle_mint)
            remaining = _selected_metadata_load_widths(book, scope, export, instructions)
            assert rank not in remaining and count not in remaining
            assert sibling_rank in remaining
    first, sibling = contracts
    contract_page = book.page(TENSOR_SHAPE_CONCORDANCE)
    latest = type(contract_page).latest
    edges_into = type(book).edges_into

    def crossed_contract(self, row):
        if self is contract_page and row == first.row:
            row = sibling.row
        return latest(self, row)

    def crossed_causes(self, cell):
        if self is book and cell == first:
            cell = sibling
        return edges_into(self, cell)

    with monkeypatch.context() as damage:
        damage.setattr(type(contract_page), "latest", crossed_contract)
        damage.setattr(type(book), "edges_into", crossed_causes)
        remaining = _selected_metadata_load_widths(book, scope, export, instructions)
        assert set(remaining) == set(geometries[1][0][2:])
        assert all(first not in proof for proof in remaining.values())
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
        phi = definitions[induction.id]
        header = next(block for block in function.blocks.values()
                      if any(op is phi for op in block.instrs))
        condition = definitions[header.instrs[-1].args[0].id]
        update = definitions[phi.args[1].id]
        length = next(op for op in definitions.values()
                      if op.op == "Load" and op.attributes.get("binding") == "resident_iterable_length")
        resident, pool = next((descriptor, pool)
                              for descriptor in module.sequence_tables[export].sequences.values()
                              for pool in descriptor.positional_child_pools
                              if pool.shape_value_id == original_shape.id)
        other_length = next(value for value in function.args if value.id == pool.length_value_id)
        capacity = next(value for value in function.args if value.id == resident.capacity_value_id)
        for instruction, position, replacement in (
            (condition, 1, length.res), (phi, 0, update.args[1]),
            (update, 1, phi.args[0]), (phi, 1, phi.args[0]),
            (length, 0, capacity), (length, 0, other_length),
        ):
            original = instruction.args[position]
            assert replacement.id != original.id
            if replacement is other_length:
                assert posted_ssa_value_fact(function, replacement.id, book=book).physical_dtype == "int64"
            else:
                assert replacement.dtype == original.dtype
            try:
                instruction.args[position] = replacement
                assert positional_child_tensor_geometry(module, function, contract) is None
                assert any(finding.kind == "positional-child-geometry"
                           for finding in sequence_lifetime_findings(module))
            finally:
                instruction.args[position] = original
        body_edge, = (cell for cell in geometries[ordinal][1]
                      if cell.page == SSA_CONTROL_EDGE and cell.row[-1] == "body")
        page_latest = type(book).latest_ref
        with monkeypatch.context() as damage:
            def missing_body_edge(self, page, row, *extra, **options):
                if self is book and page == body_edge.page and row == body_edge.row:
                    return None
                return page_latest(self, page, row, *extra, **options)
            damage.setattr(type(book), "latest_ref", missing_body_edge)
            assert positional_child_tensor_geometry(module, function, contract) is None
        branch = header.instrs[-1]
        assert next(iter(function.blocks)) == "entry"
        with monkeypatch.context() as damage:
            reordered = {header.name: header, **function.blocks}
            assert next(iter(reordered)) == header.name and "entry" in reordered
            damage.setattr(function, "blocks", reordered)
            assert positional_child_tensor_geometry(module, function, contract) is None
        with monkeypatch.context() as damage:
            damage.setitem(branch.attributes, "true_target", branch.attributes["false_target"])
            assert positional_child_tensor_geometry(module, function, contract) is None
        true_body, exit_name = (branch.attributes[key] for key in ("true_target", "false_target"))
        with monkeypatch.context() as damage:
            damage.setitem(branch.attributes, "true", exit_name)
            assert positional_child_tensor_geometry(module, function, contract) is None
        for name in phi.attributes["incoming_blocks"]:
            terminal = function.blocks[name].instrs[-1]
            assert terminal.op == "Br" and terminal.attributes["target"] == header.name
            with monkeypatch.context() as damage:
                damage.setitem(terminal.attributes, "target", true_body)
                assert positional_child_tensor_geometry(module, function, contract) is None
                assert any(finding.kind == "positional-child-geometry"
                           for finding in sequence_lifetime_findings(module))
        exit_block = function.blocks[exit_name]
        terminal = exit_block.instrs[-1]
        assert terminal.op == "Ret" and not exit_block.successors
        with monkeypatch.context() as damage:
            damage.setattr(terminal, "op", "Br")
            damage.setattr(terminal, "args", [])
            damage.setattr(terminal, "attributes", {"target": true_body})
            assert positional_child_tensor_geometry(module, function, contract) is None
            # Make the false edge's detour coherent with the projected CFG.
            # Header and body still dominate the read as nodes; only the
            # exact true-edge test detects how it became reachable.
            damage.setattr(exit_block, "successors", [true_body])
            dominators = CorrelationTable._dominators(function)[true_body]
            assert {header.name, true_body} <= dominators and exit_name not in dominators
            assert positional_child_tensor_geometry(module, function, contract) is None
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
        expected = sum(10 * len(range(count + off)) + len(range(count + off + 2)) + addend
                       for off, addend in zip(offsets, read_offsets))
        assert np.asarray(execution.run().buffers[output]).item() == expected
