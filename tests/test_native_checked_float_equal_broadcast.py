"""Checked float equality reads conformed spans and produces owned Boolean data."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler import ssa_record_return_state
from src.compiler.concordance_declarations import (
    TENSOR_OWNED_HEAP_BINDING, TENSOR_RUNTIME_BROADCAST_VALIDITY,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import CorrelationTable, identity_book
from src.compiler.native_faults import NativeValueError
from src.compiler.ssa_c_backend import emit_ssa_module_to_c


SOURCE = """
def make(count: int, other: int, start: int, other_start: int) -> tuple[AbstractTensor, AbstractTensor]:
    return (AbstractTensor.arange(count) + start).to_dtype('float64'), (AbstractTensor.arange(other) + other_start).to_dtype('float64')

def root(count: int, other: int, start: int, other_start: int):
    addends = _OFFSETS
    rows = [make(count + offset, other + offset, start, other_start) for offset in addends]
    total = 0.0
    for (left, right), offset in zip(rows, addends):
        total = total + (left == right).to_dtype('int64').sum().item() + offset
    return total
"""


def test_checked_float_equal_conforms_both_float_spans(tmp_path, monkeypatch):
    parameters = ("count", "other", "start", "other_start")
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [{
            "function": "root", "parameter": name, "storage": "scalar",
            "dtype": "int64", "rank": 0, "python_type": "builtins.int",
        } for name in parameters],
        "records": {}, "bindings": [],
    })
    module, _, (export,) = lower_ast_source_to_ssa(
        SOURCE, "root", name="selected_checked_float_equal",
        python_bindings={"AbstractTensor": AbstractTensor, "_OFFSETS": (0,)},
        extraction_contract=contract, tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    assert CorrelationTable.build(module).findings(module) == []
    book = identity_book(module)
    checks = book.page(TENSOR_RUNTIME_BROADCAST_VALIDITY)
    row, = (row for row in checks.rows() if checks.latest(row)[0] == "equal")
    fact = checks.latest(row)
    function = module.functions[row[1]]
    instructions = tuple(op for block in function.blocks.values() for op in block.instrs)
    definitions = {int(op.res.id): op for op in instructions if op.res is not None}
    equal = definitions[row[2]]
    left, right = (definitions[int(arg.id)] for arg in equal.args)
    table = module.tensor_tables[function.name]
    owners = book.page(TENSOR_OWNED_HEAP_BINDING)

    assert (int(left.args[0].id), int(right.args[0].id)) == fact[1:3]
    original_carriers = {table.by_id(value).data_value_id for value in fact[1:3]}
    owned_carriers = set()
    owner_ids = set()
    for instruction, dtype in ((left, "float64"), (right, "float64"), (equal, "bool")):
        value_id = int(instruction.res.id)
        descriptor = table.by_id(value_id)
        carrier, owner, count, element = owners.latest((*row[:2], value_id))
        assert (carrier, owner) == (descriptor.data_value_id, descriptor.heap_owner_value_id)
        assert (count, element) == (fact[14], dtype)
        owned_carriers.add(carrier)
        owner_ids.add(owner)
    assert len(original_carriers) == 2 and len(owner_ids) == len(owned_carriers) == 3
    assert original_carriers.isdisjoint(owned_carriers)

    guard, = (op for op in instructions if op.op == "CondBr"
              and op.attributes.get("true_target") == fact[-2])
    audit = CorrelationTable._tensor_runtime_broadcast_validity_findings

    def refused():
        return any(item.function == row[1] and item.value_id == row[2] for item in audit(module))

    read_fact = ssa_record_return_state.posted_ssa_value_fact

    def wrong_operand_dtype(checked_function, value_id, *args, **kwargs):
        physical = read_fact(checked_function, value_id, *args, **kwargs)
        if checked_function is function and value_id == fact[2]:
            return replace(physical, physical_dtype="int64")
        return physical

    with monkeypatch.context() as damage:
        damage.setattr(ssa_record_return_state, "posted_ssa_value_fact", wrong_operand_dtype)
        assert refused()
    for instruction, replacements in (
        (equal, equal.args[::-1]),
        (right, [left.res, *right.args[1:]]),
        (left, [*left.args[:1], right.args[1], *left.args[2:]]),
        (left, [*left.args[:2], right.args[2], *left.args[3:]]),
    ):
        with monkeypatch.context() as damage:
            damage.setattr(instruction, "args", replacements)
            assert refused()
    with monkeypatch.context() as damage:
        damage.setattr(equal, "op", "Ne")
        assert refused()
    with monkeypatch.context() as damage:
        damage.setitem(left.attributes, "callee", "broadcast_int64")
        assert refused()
    with monkeypatch.context() as damage:
        damage.delitem(guard.attributes, "runtime_broadcast_error")
        assert refused()
    assert not refused()

    artifact = emit_ssa_module_to_c(module, export)
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path / "selected_checked_float_equal")
    entry = module.functions[export]
    ports = dict(entry.metadata["parameter_names"])
    output, = (op.args[0].id for block in entry.blocks.values() for op in block.instrs
               if op.op == "Ret" and not op.attributes.get("fault_exit"))

    def execute(count, other, start, other_start):
        feeds = {
            ports[name]: np.asarray(value, dtype=np.int64)
            for name, value in zip(parameters, (count, other, start, other_start), strict=True)
        }
        return np.asarray(artifact.prepare_execution(feeds).run().buffers[output]).item()

    for count, other, start, other_start in (
        (1, 3, 2, 1), (3, 1, 1, 2), (3, 3, 1, 1), (0, 1, 0, 0), (1, 0, 0, 0),
    ):
        expected = np.count_nonzero(np.arange(count) + start == np.arange(other) + other_start)
        assert execute(count, other, start, other_start) == expected
    with pytest.raises(NativeValueError, match=r"incompatible broadcast shapes.*code 100"):
        execute(2, 3, 1, 1)
