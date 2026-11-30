"""An owned source span reaches cumsum through authored Mul/Mod geometry."""
from pathlib import Path

import numpy as np
import pytest

from src.common.tensors import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler import tensor_ssa_lowering as tensor
from src.compiler.concordance_declarations import (
    TENSOR_OWNED_HEAP_BINDING, TENSOR_RUNTIME_BROADCAST_VALIDITY,
    TENSOR_RUNTIME_SCAN_GEOMETRY,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable, Ref, identity_book
from src.compiler.ssa_c_backend import emit_ssa_module_to_c


SOURCE = """\
def make(count: int) -> AbstractTensor:
    return AbstractTensor.arange(count).to_dtype('int64')

def root(values: AbstractTensor, count: int):
    inverse = make(count)
    weighted = (values * inverse) % 17
    return weighted.cumsum(dim=0).sum().item()
"""


@pytest.mark.parametrize(("reverse_mul", "expected_offset"), [(False, 8), (True, 5)])
def test_weighted_source_scan_retains_its_transport_and_owner(monkeypatch, tmp_path, reverse_mul, expected_offset):
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [
            {"function": "root", "parameter": "count", "storage": "scalar",
             "dtype": "int64", "rank": 0, "python_type": "builtins.int"},
            {"function": "root", "parameter": "values", "storage": "span",
             "dtype": "int64", "rank": 1,
             "python_type": "src.common.tensors.abstraction.AbstractTensor"},
        ],
        "records": {}, "bindings": [],
    })
    original = tensor.pending_source_scan_geometry
    keys = []
    checked_offsets = []

    def inspect(module, caller, graph, plans, item, *, book):
        pending = original(module, caller, graph, plans, item, book=book)
        if pending is None or pending.weighted is None:
            return pending
        region = module.functions[pending.weighted.function]
        modulo, = (ins for block in region.blocks.values() for ins in block.instrs
                   if ins.op == "Mod" and ins.res.id == pending.source_id)
        invocation, = (ins for block in module.functions[caller].blocks.values()
                       for ins in block.instrs
                       if ins.attributes.get("callee") == region.name)
        with monkeypatch.context() as damage:
            damage.setitem(invocation.attributes, "feed_ids",
                           tuple(reversed(invocation.attributes["feed_ids"])))
            assert original(module, caller, graph, plans, item, book=book) is None
        with monkeypatch.context() as damage:
            damage.setattr(modulo, "args", list(reversed(modulo.args)))
            assert original(module, caller, graph, plans, item, book=book) is None
        keys.append(pending)
        return pending

    fulfill = tensor.linked_source_scan_geometry_fulfilled

    def inspect_fulfillment(module, pending, *, book):
        assert fulfill(module, pending, book=book)
        weighted = pending.weighted
        feed = weighted.pending_feed_id
        broadcast = book.page(TENSOR_RUNTIME_BROADCAST_VALIDITY).latest((
            pending.scope, weighted.function, weighted.multiply_result_id,
        ))
        assert broadcast[1 if reverse_mul else 2] == feed
        offset = 5 if broadcast[3] == feed else 8
        assert offset == expected_offset
        assert broadcast[3 if offset == 5 else 4] == feed
        region = module.functions[weighted.function]
        metadata, _ = tensor._dynamic_tensor_geometry_evidence(module, region, feed)
        assert tuple(value.id for value in metadata) == broadcast[offset:offset + 3]
        other_offset = 8 if offset == 5 else 5
        assert broadcast[offset:offset + 3] != broadcast[other_offset:other_offset + 3]
        checked_offsets.append(offset)
        return True

    monkeypatch.setattr(tensor, "linked_source_scan_geometry_fulfilled", inspect_fulfillment)
    monkeypatch.setattr(tensor, "pending_source_scan_geometry", inspect)
    module, _, exports = lower_ast_source_to_ssa(
        SOURCE.replace("values * inverse", "inverse * values") if reverse_mul else SOURCE,
        "root", name="weighted_region_cumsum",
        extraction_contract=contract, python_bindings={"AbstractTensor": AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(), progress_bars=False,
    )
    pending, = keys
    assert checked_offsets == [expected_offset]
    assert not CorrelationTable.build(module).findings(module)

    book = identity_book(module)
    row = (pending.scope, pending.consumer, pending.result_id)
    scan = book.latest_ref(TENSOR_RUNTIME_SCAN_GEOMETRY, row)
    source_owner = book.latest_ref(TENSOR_OWNED_HEAP_BINDING, (
        pending.scope, pending.weighted.function, pending.source_id,
    ))
    scan_owner = book.latest_ref(TENSOR_OWNED_HEAP_BINDING, row)
    edges = book.edges_into
    assert source_owner != scan_owner
    assert source_owner in {parent for parent, _ in edges(scan)}
    stale = Ref(source_owner.page, source_owner.row, source_owner.column + 1)
    for replacement in (None, scan_owner, stale):
        def damaged_edges(target):
            for parent, stage in edges(target):
                if target == scan and parent == source_owner:
                    if replacement is not None:
                        yield replacement, stage
                else:
                    yield parent, stage

        with monkeypatch.context() as damage:
            damage.setattr(book, "edges_into", damaged_edges)
            assert CorrelationTable._tensor_runtime_scan_geometry_findings(module)

    artifact = emit_ssa_module_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "weighted_region_cumsum")
    root = module.functions[exports[0]]
    parameters = dict(root.metadata["parameter_names"])
    output, = (value.id for block in root.blocks.values()
               for ins in block.instrs if ins.op == "Ret" for value in ins.args)
    for n in (0, 1, 7):
        values = np.arange(n, dtype=np.int64) - 3
        expected = np.cumsum((values * np.arange(n, dtype=np.int64)) % 17).sum()
        actual = artifact.prepare_execution({
            parameters["values"]: values,
            parameters["count"]: np.asarray(n, dtype=np.int64),
        }).run()
        assert np.asarray(actual.buffers[output]).item() == expected
