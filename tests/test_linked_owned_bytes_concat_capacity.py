"""A returned bytes concat and its caller must describe the same result arena."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.compiler.concordance_declarations import ARGUMENT_BINDING, SOURCE_OWNED_SEQUENCE_RETURN
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable
from src.compiler.ssa_c_backend import emit_ssa_module_to_c
from src.compiler.ssa_storage_requirements import public_owned_sequence_returns
from src.compiler.work_contract import active_contract, scoped_work_contract, with_expansion_policy
from src.transmogrifier.ssa import SSASequenceCapacityPolicy


def lower_wrapper(expression):
    source = f"""def encode(data: bytes, dictionary: bytes) -> bytes:
    return {expression}

def root(data: bytes, dictionary: bytes) -> bytes:
    return encode(data, dictionary)
"""
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [
            {"function": "root", "parameter": name, "storage": "span", "dtype": "int64",
             "rank": 1, "python_type": "builtins.bytes"}
            for name in ("data", "dictionary")
        ],
        "records": {}, "bindings": [],
    })
    with scoped_work_contract(with_expansion_policy(
        active_contract(), dict(inline_depth=0, unroll_depth=0, custom_version_depth=0)
    )):
        module, _, (root,) = lower_ast_source_to_ssa(
            source, "root", name="concat_return", extraction_contract=contract,
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=lambda _: None, progress_bars=False,
        )
    return module, root


def test_linked_owned_concat_binds_the_entire_dynamic_arena(monkeypatch, tmp_path):
    module, root = lower_wrapper("dictionary + data")
    caller = module.functions[root]
    record, = (record for record in module.call_table[root] if record.resolution == "native_call")
    child = record.callee_symbol
    call, = (op for block in caller.blocks.values() for op in block.instrs
             if op.op == "Call" and op.attributes.get("callee") == child
             and op.attributes.get("plan_callsite_id") == record.callsite_id)
    (child_id, caller_id), = record.result_bindings
    source = module.sequence_tables[child].by_id(child_id)
    result = module.sequence_tables[root].by_id(caller_id)
    for descriptor in (source, result):
        assert descriptor.capacity_policy is SSASequenceCapacityPolicy.DYNAMIC
        assert descriptor.column_dtypes == ("int64",)
        assert len(descriptor.column_value_ids) == 1
        assert descriptor.heap_owner_value_id is not None

    book = module.metadata["identity_book"]
    actuals = dict(zip(call.attributes["callee_input_ids"], (v.id for v in call.args), strict=True))
    for formal, actual in zip(
        (*source.column_value_ids, source.length_address_id, source.capacity_value_id,
         source.status_address_id, source.heap_owner_value_id),
        (*result.column_value_ids, result.length_address_id, result.capacity_value_id,
         result.status_address_id, result.heap_owner_value_id), strict=True,
    ):
        assert (formal, "caller_storage", actual) in record.frame_bindings
        assert actuals[formal] == actual
        row = (child, root, formal, record.callsite_id)
        assert book.page(ARGUMENT_BINDING).latest(row) == ("caller_storage", actual)

    child_port, = public_owned_sequence_returns(module, child)
    public_port, = public_owned_sequence_returns(module, root)
    assert child_port.data_id == child_id
    assert (public_port.data_id, public_port.length_id, public_port.capacity_id, public_port.owner_id) == (
        caller_id, result.length_address_id, result.capacity_value_id, result.heap_owner_value_id,
    )
    with monkeypatch.context() as damaged:
        damaged.setitem(call.attributes, "callee_input_ids", call.attributes["callee_input_ids"][:-1])
        assert not public_owned_sequence_returns(module, root)
    capacity_init, = (op for block in caller.blocks.values() for op in block.instrs
                      if op.attributes.get("binding") == "ssa_call_result_sequence_capacity")
    with monkeypatch.context() as damaged:
        damaged.setattr(capacity_init, "args", [capacity_init.args[0], call.res])
        assert not public_owned_sequence_returns(module, root)

    # Dropping an operand's class evidence invalidates the bytes ownership claim.
    page = book.page(SOURCE_OWNED_SEQUENCE_RETURN)
    cell, = (book.latest_ref(SOURCE_OWNED_SEQUENCE_RETURN, row) for row in page.rows())
    proof = page.cell(cell.row, cell.column)
    assert not CorrelationTable._source_owned_sequence_return_findings(module)
    try:
        page._stamp(cell.row, cell.column, replace(proof, class_cells=proof.class_cells[:-1]))
        assert CorrelationTable._source_owned_sequence_return_findings(module)
        assert not public_owned_sequence_returns(module, root)
    finally:
        page._stamp(cell.row, cell.column, proof)

    artifact = emit_ssa_module_to_c(module, root)
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "forwarded_concat")
    parameters = dict(caller.metadata["parameter_names"])
    for data, dictionary in ((b"", b""), (b"\x00\xff", b"ctx"), (bytes(range(256)), b"H")):
        execution = artifact.prepare_execution({
            parameters["data"]: np.frombuffer(data, dtype=np.uint8),
            parameters["dictionary"]: np.frombuffer(dictionary, dtype=np.uint8),
        })
        for _ in range(2):
            execution.run()
            assert bytes(execution.buffers[public_port.data_id].tolist()) == dictionary + data


def test_forwarded_borrowed_bytes_keep_their_fixed_storage():
    module, root = lower_wrapper("data")
    caller = module.functions[root]
    table = module.sequence_tables[root]
    parameters = dict(caller.metadata["parameter_names"])
    for name in ("data", "dictionary"):
        descriptor = table.by_id(parameters[name])
        assert descriptor.capacity_policy is SSASequenceCapacityPolicy.FIXED
        assert descriptor.heap_owner_value_id is None
    assert not public_owned_sequence_returns(module, root)
    assert not tuple(module.metadata["identity_book"].page(SOURCE_OWNED_SEQUENCE_RETURN).rows())
