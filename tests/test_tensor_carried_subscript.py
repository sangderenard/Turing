"""A tensor subscript in a source loop reads the current Phi, not its seed."""
import numpy as np
import pytest

from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)
from src.compiler.work_contract import PRESETS, scoped_work_contract
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from pathlib import Path


@pytest.mark.parametrize("loop", [
    "while at < count:\n        value = value + table[at]\n        at = at + 1",
    "for at in range(count):\n        value = value + table[at]",
])
def test_carried_tensor_index_native(loop, tmp_path):
    source = ("def traverse(table, count: int):\n    at = 0\n"
              "    value = table[0] * 0.0\n    " + loop + "\n    return value\n")
    contract = ExtractionContract(Path(__file__).parents[1] / "extraction_contracts/program_extraction.yaml").with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "traverse", "parameter": "table", "storage": "span",
             "dtype": "float64", "rank": 1, "shape": [16],
             "python_type": "src.common.tensors.abstraction.AbstractTensor"},
            {"function": "traverse", "parameter": "count", "storage": "scalar",
             "dtype": "int64", "rank": 0, "python_type": "builtins.int"},
        ]})
    with scoped_work_contract(PRESETS["fast"]):
        module, _outputs, exports = lower_ast_source_to_ssa(source, "traverse",
            name="carried_tensor_index", extraction_contract=contract,
            runtime_closure_only=True, progress=lambda _: None, progress_bars=False)
    entry = exports[0]
    root = module.functions[entry]
    parameters = dict(root.metadata["parameter_names"])
    result_id = next(v.id for b in root.blocks.values() for i in b.instrs
                     if str(i.op) == "Ret" for v in i.args)
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert emitted.complete, emitted.shortfalls
    native = compile_artifact(emitted, directory=tmp_path)
    table = np.arange(16, dtype=np.float64) ** 2 + 3.0
    for count in (0, 1, 5, 16):
        result = prepare_artifact_execution(native, {
            parameters["table"]: table,
            parameters["count"]: np.array(count, dtype=np.int64),
        }).run()
        assert float(result.buffers[result_id].reshape(-1)[0]) == table[:count].sum()
