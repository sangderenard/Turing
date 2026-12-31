"""A value computed before a loop never shares a region with work on the loop's result.

The loop body reads ``side``; the statement after the loop reads ``side`` and
the total the loop leaves.  The store in the body carries nothing into the
total, so only the loop itself orders ``side`` before ``side * total``.
"""

import numpy as np

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact,
    emit_ssa_function_to_llvm,
    prepare_artifact_execution,
)
from pathlib import Path

SOURCE = '''
def tally(a, v, b):
    total = 0.0
    side = a[0] ** 0.5 / 3.0
    for free in range(4):
        part = 0.0
        for add in range(3):
            part = part + a[free * 3 + add]
        total = total + part / 2.0 * v[free]
        b[2 + free] = side * part / 2.0 * v[free]
    b[0] = side * total
    return b
'''


def test_total_read_after_its_loop_with_a_value_the_loop_also_reads(tmp_path):
    sheets = Path(__file__).resolve().parents[1] / "extraction_contracts"
    sizes = {"a": 12, "v": 4, "b": 6}
    contract = ExtractionContract(
        sheets / "program_extraction.yaml"
    ).with_execution_file(
        sheets / "vehicle_full_native_execution.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": [
        {
            "function": "tally", "parameter": name, "storage": "span",
            "dtype": "float64", "rank": 1, "shape": [size],
            "python_type": "src.common.tensors.abstraction.AbstractTensor",
        }
        for name, size in sizes.items()
    ]})
    module, _, _ = lower_ast_source_to_ssa(
        SOURCE, "tally", name="tally_order", extraction_contract=contract,
    )
    entry = "tally_order__tally"
    ids = {
        str(name): int(value)
        for name, value in module.functions[entry].metadata["parameter_names"]
    }
    artifact = emit_ssa_function_to_llvm(module, entry, entry_name="tally_order")
    assert not artifact.shortfalls
    artifact = compile_artifact(artifact, directory=tmp_path)

    a = np.linspace(0.5, 3.1, 12)
    v = np.array([0.3, -1.2, 0.7, 2.0])
    b = np.zeros(6)
    expected = np.zeros(6)
    scope: dict = {}
    exec(SOURCE, scope)
    scope["tally"](a, v, expected)

    run = prepare_artifact_execution(
        artifact, {ids["a"]: a, ids["v"]: v, ids["b"]: b},
    )
    run.run()
    np.testing.assert_allclose(run.buffers[ids["b"]], expected, rtol=1e-13)
