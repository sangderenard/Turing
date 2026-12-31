from pathlib import Path

import numpy as np
import pytest

from src.compiler.concordance_declarations import SOURCE_SEQUENCE_MUTATION
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import IdentityBook
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)


@pytest.mark.parametrize("read_back", (False, True), ids=("mutation_only", "read_back"))
def test_pop_through_unannotated_record_alias_updates_original_native_mapping(tmp_path, read_back):
    source = """\
class State:
    readings: dict

def writer(sim, key: int, remove: bool):
    out = sim.readings
    for held in range(key, key + 1):
        if remove:
            out.pop(held, None)

def root(unit, key: int, remove: bool):
    writer(unit, key, remove)
"""
    if read_back:
        source = source.replace(
            "def root", "    return sim.readings.get(key, -99.0)\n\ndef root",
        ).replace("    writer(unit", "    return writer(unit")
    contract_path = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    contract = ExtractionContract(contract_path).with_program_abi({
        "records": {"State": {"identity": "State", "fields": {"readings": {
            "storage": "keyed", "dtype": "float64", "rank": 1, "mutable": True,
            "key_encoding": "integer_identity",
        }}}},
        "bindings": [{"function": "root", "parameter": "unit", "record": "State"}],
        "values": [],
    })
    book = IdentityBook()
    module, _, (symbol,) = lower_ast_source_to_ssa(
        source, "root", name="record_mapping_pop", extraction_contract=contract,
        identity_book=book, runtime_closure_only=True,
        progress=lambda _: None, progress_bars=False,
    )
    effects = book.page(SOURCE_SEQUENCE_MUTATION)
    assert any(
        row[0][-1] == "writer" and effects.latest(row)[1:3] == ("pop", "unique")
        for row in effects.rows()
    )

    root = module.functions[symbol]
    parameters = dict(root.metadata["parameter_names"])
    returned = next(ins.args for block in root.blocks.values() for ins in block.instrs
                    if ins.op == "Ret")
    parts = {
        arg.accounting["program_abi_keyed_part"]: arg.id for arg in root.args
        if (arg.accounting or {}).get("program_abi_keyed_owner") == "readings"
    }
    call = next(ins for block in root.blocks.values() for ins in block.instrs
                if ins.op == "Call")
    writer = module.functions[call.attributes["callee"]]
    delete = next(
        ins for block in writer.blocks.values() for ins in block.instrs
        if (ins.attributes or {}).get("ssa_sequence_operation") == "table_delete"
    )
    mapping = module.sequence_tables[writer.name].sequences[int(delete.args[0].id)]
    originals = {
        formal.id: actual.id for formal, actual in zip(writer.args, call.args, strict=True)
    }
    assert tuple(originals[column] for column in mapping.column_value_ids) == (
        parts["keys"], parts["values"],
    )
    assert originals[mapping.length_address_id] == parts["length"]
    live_flags = originals[mapping.live_flags_value_id]

    llvm = emit_ssa_function_to_llvm(module, symbol)
    assert llvm.complete, llvm.shortfalls
    compiled = compile_artifact(llvm, directory=tmp_path)
    keys = np.array([2, 4, 7], dtype=np.int64)
    values = np.array([9.25, 10.5, -0.75], dtype=np.float64)
    length = np.array([3], dtype=np.int64)
    live = np.ones(3, dtype=np.bool_)
    expected = dict(zip(keys.tolist(), values.tolist()))

    # The native descriptor's live bits carry deletion without moving rows.
    # Reuse the very same caller buffers, including on a repeated hit as a miss.
    for key, remove in ((3, True), (2, False), (2, True), (2, True), (4, True)):
        result = prepare_artifact_execution(compiled, {
            parameters["key"]: np.array([key], dtype=np.int64),
            parameters["remove"]: np.array([remove], dtype=np.bool_),
            parts["keys"]: keys,
            parts["values"]: values,
            parts["length"]: length,
            live_flags: live,
        }).run()
        if remove:
            expected.pop(key, None)
        if read_back:
            (value,) = returned
            assert result.buffers[value.id].item() == expected.get(key, -99.0)
        assert dict(zip(keys[live].tolist(), values[live].tolist())) == expected
        np.testing.assert_array_equal(result.buffers[live_flags], live)
        np.testing.assert_array_equal(keys, [2, 4, 7])
        np.testing.assert_array_equal(values, [9.25, 10.5, -0.75])
        assert length.item() == 3
