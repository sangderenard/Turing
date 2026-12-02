"""A private cumsum waits for the exact linked source result's geometry."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.common.tensors import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler import tensor_ssa_lowering as tensor
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable
from src.compiler.precompile_to_ssa import SSALoweringIncompleteError
from src.compiler.ssa_c_backend import emit_ssa_module_to_c


SOURCE = """\
def make(count: int) -> AbstractTensor:
    return AbstractTensor.arange(count).to_dtype('int64')

def root(count: int):
    values = make(count)
    return values.cumsum(dim=0).sum().item()
"""


def _compile():
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [{
            "function": "root", "parameter": "count", "storage": "scalar",
            "dtype": "int64", "rank": 0, "python_type": "builtins.int",
        }],
        "records": {}, "bindings": [],
    })
    return lower_ast_source_to_ssa(
        SOURCE, "root", name="called_span_cumsum",
        extraction_contract=contract, python_bindings={"AbstractTensor": AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(), progress_bars=False,
    )


def test_linked_source_cumsum_waits_for_exact_geometry(monkeypatch, tmp_path):
    admission = tensor.pending_source_scan_geometry
    fulfillment = tensor.linked_source_scan_geometry_fulfilled
    checked = []

    def inspect_admission(module, caller, graph, plans, item, *, book):
        pending = admission(module, caller, graph, plans, item, book=book)
        if pending is None:
            return None
        assert admission(
            module, caller, graph, plans,
            replace(item, pending_scan_result=None), book=book,
        ) is None
        source_block, producer = next(
            (block, ins)
            for block in module.functions[caller].blocks.values() for ins in block.instrs
            if ins.attributes.get("plan_callsite_id") == pending.call_binding.row[-1]
        )
        use = next(ins for ins in source_block.instrs
                   if ins.attributes.get("callee") == pending.consumer)
        for field, values in (
            ("output_ids", ((), (pending.source_id + 1,))),
            ("plan_callsite_id", (None, pending.call_binding.row[-1] + 1)),
        ):
            for value in values:
                with monkeypatch.context() as damage:
                    damage.setitem(producer.attributes, field, value)
                    assert admission(module, caller, graph, plans, item, book=book) is None
        index = source_block.instrs.index(producer)
        source_block.instrs.pop(index)
        source_block.instrs.insert(source_block.instrs.index(use) + 1, producer)
        try:
            assert admission(module, caller, graph, plans, item, book=book) is None
        finally:
            source_block.instrs.remove(producer)
            source_block.instrs.insert(index, producer)
        checked.append(pending)
        return pending

    def inspect_fulfillment(module, pending, *, book):
        assert pending in checked
        assert not fulfillment(module, replace(pending, result_id=pending.result_id + 1), book=book)
        assert not fulfillment(module, replace(
            pending, callee_result_id=pending.callee_result_id + 1,
        ), book=book)
        producer = next(
            ins for block in module.functions[pending.caller].blocks.values()
            for ins in block.instrs
            if ins.attributes.get("plan_callsite_id") == pending.call_binding.row[-1]
        )
        with monkeypatch.context() as damage:
            damage.delitem(producer.attributes, "plan_callsite_id")
            assert not fulfillment(module, pending, book=book)
        return fulfillment(module, pending, book=book)

    monkeypatch.setattr(tensor, "pending_source_scan_geometry", inspect_admission)
    monkeypatch.setattr(tensor, "linked_source_scan_geometry_fulfilled", inspect_fulfillment)
    module, _, exports = _compile()
    assert len(checked) == 1
    assert not CorrelationTable.build(module).findings(module)
    artifact = emit_ssa_module_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "called_span_cumsum")
    root = module.functions[exports[0]]
    parameter = dict(root.metadata["parameter_names"])["count"]
    output, = (
        value.id for block in root.blocks.values()
        for ins in block.instrs if ins.op == "Ret" for value in ins.args
    )
    for count in (0, 1, 7):
        source = np.arange(count, dtype=np.int64)
        result = artifact.prepare_execution({parameter: np.asarray(count, dtype=np.int64)})
        assert np.asarray(result.run().buffers[output]).item() == np.cumsum(source).sum()


def test_linked_source_cumsum_refuses_if_retry_never_produces_receipt(monkeypatch):
    original = tensor.complete_tensor_call_closure
    skipped = []

    def omit_linked_retry(module, reference, **kwargs):
        if module.call_table is not None and not kwargs.get("initial_all"):
            skipped.append(True)
            return ()
        return original(module, reference, **kwargs)

    monkeypatch.setattr(tensor, "complete_tensor_call_closure", omit_linked_retry)
    with pytest.raises(SSALoweringIncompleteError, match="cumsum"):
        _compile()
    assert skipped == [True]
