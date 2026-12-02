"""Specialized tuple formals retain operand provenance inside source loops."""
from pathlib import Path

import numpy as np

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)
from src.compiler.work_contract import PRESETS, scoped_work_contract


def test_tuple_formals_in_native_loop(tmp_path):
    source = '''def accumulate(pair, count):
    total = pair[0] * 0.0
    for at in range(count):
        total = total + pair[0] + pair[1]
    return total

def solve(values, count: int):
    return accumulate((values[0], values[1]), count)
'''
    contract = ExtractionContract(Path(__file__).parents[1] / "extraction_contracts/program_extraction.yaml").with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "solve", "parameter": "values", "storage": "span",
             "dtype": "float64", "rank": 1, "shape": [2],
             "python_type": "src.common.tensors.abstraction.AbstractTensor"},
            {"function": "solve", "parameter": "count", "storage": "scalar",
             "dtype": "int64", "rank": 0, "python_type": "builtins.int"},
        ]})
    with scoped_work_contract(PRESETS["fast"]):
        module, _, exports = lower_ast_source_to_ssa(source, "solve",
            name="tuple_formal_loop", extraction_contract=contract,
            runtime_closure_only=True, progress=lambda _: None, progress_bars=False)
    entry = exports[0]
    root = module.functions[entry]
    parameters = dict(root.metadata["parameter_names"])
    result_id = next(v.id for b in root.blocks.values() for i in b.instrs
                     if str(i.op) == "Ret" for v in i.args)
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert emitted.complete, emitted.shortfalls
    native = compile_artifact(emitted, directory=tmp_path)
    for count in (0, 1, 5):
        result = prepare_artifact_execution(native, {
            parameters["values"]: np.array([2.0, 7.0], dtype=np.float64),
            parameters["count"]: np.array(count, dtype=np.int64),
        }).run()
        assert float(result.buffers[result_id].reshape(-1)[0]) == 9.0 * count
