"""Two authored tensor return slots retain distinct ownership and geometry."""
from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.compiler.concordance_declarations import (
    CALLSITE_RETURN_MEMBER, TENSOR_METADATA_RESULT_BINDING, TENSOR_SOURCE_OWNED_RETURN,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable, identity_book
from src.compiler.ssa_c_backend import emit_ssa_module_to_c


@pytest.mark.parametrize("cast", ["", ".to_dtype('float64')"], ids=["nonowned", "owned"])
def test_source_tensor_pair_uses_exact_return_ordinals(cast, tmp_path, monkeypatch):
    source = f"""
def make(count: int):
    left = AbstractTensor.arange(count){cast}
    right = AbstractTensor.arange(count + 2){cast}
    return left, right

def root(count: int):
    left, right = make(count)
    return left.sum().item() + right.sum().item()
"""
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
        source, "root", name="source_owned_pair", python_bindings={"AbstractTensor": AbstractTensor},
        extraction_contract=contract, tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    book = identity_book(module)
    assert CorrelationTable.build(module).findings(module) == []
    root = module.functions[export]
    call, = (op for block in root.blocks.values() for op in block.instrs
             if op.op == "Call" and op.attributes.get("source_linked"))
    metadata = book.page(TENSOR_METADATA_RESULT_BINDING)
    metadata_rows = [row for row in metadata.rows() if row[1:3] == (call.res.id, call.attributes["callee"])]
    assert len(metadata_rows) == 2
    assert len({metadata.latest(row)[2][2] for row in metadata_rows}) == 2
    page = book.page(TENSOR_SOURCE_OWNED_RETURN)
    if not cast:
        assert not page.rows()
        return

    rows = tuple(page.rows())
    assert len(rows) == 2
    facts = tuple(page.latest(row) for row in rows)
    for column in range(6):
        assert len({fact[column] for fact in facts}) == 2
    member_cells = tuple(
        dependency for row in rows
        for dependency, _stage in book.edges_into(book.latest_ref(TENSOR_SOURCE_OWNED_RETURN, row))
        if dependency.page == CALLSITE_RETURN_MEMBER
    )
    assert {cell.row[2] for cell in member_cells} == {0, 1}

    with monkeypatch.context() as broken:
        original = call.attributes["output_positions"]
        broken.setitem(call.attributes, "output_positions", (original[1], original[0], *original[2:]))
        assert CorrelationTable._tensor_source_owned_return_findings(module)

    with monkeypatch.context() as broken:
        missing = next(cell for cell in member_cells if cell.row[2] == 1)
        latest_ref = type(book).latest_ref

        def without_second_member(self, page, row, *args, **kwargs):
            if self is book and page == missing.page and row == missing.row:
                return None
            return latest_ref(self, page, row, *args, **kwargs)

        broken.setattr(type(book), "latest_ref", without_second_member)
        assert CorrelationTable._tensor_source_owned_return_findings(module)

    assert CorrelationTable.build(module).findings(module) == []
    artifact = emit_ssa_module_to_c(module, export)
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path)
    count_port = dict(root.metadata["parameter_names"])["count"]
    output, = (value.id for block in root.blocks.values() for op in block.instrs
               if op.op == "Ret" for value in op.args)
    for count in (0, 1, 7):
        execution = artifact.prepare_execution({count_port: np.asarray(count, dtype="int64")})
        expected = sum(range(count)) + sum(range(count + 2))
        assert np.asarray(execution.run().buffers[output]).item() == expected
