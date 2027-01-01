"""The admitted PRNG constructor must reach a native tensor, across a join."""

import numpy as np

from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


CHOICE = """
from src.common.tensors import AbstractTensor
from src.common.tensors.abstraction_methods.random import RANDOM_KIND

def root(x: AbstractTensor, use_random: bool, n: int):
    if use_random:
        direction = AbstractTensor.random_tensor((3,), device="cpu", kind=RANDOM_KIND.PRNG)
    else:
        direction = x
    return direction * n
"""


def test_uniform_prng_constructor_at_join(tmp_path, monkeypatch):
    from src.common.tensors.abstraction_methods import random

    monkeypatch.setattr(random, "_MODULE_SEED", None)
    contract = ExtractionContract(
        "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": "x", "storage": "span",
             "rank": 1, "dtype": "float64", "shape": [3],
             "python_type": "AbstractTensor"},
        ],
    })
    module, outputs, exports = lower_ast_source_to_ssa(
        CHOICE, "root", name="random_choice", extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False, identity_log_level="summary",
    )
    report = concordance_report(module)
    assert report.splitlines()[0].endswith(", 0 finding(s)"), report
    entry, = exports
    params = dict(module.functions[entry].metadata["parameter_names"])
    output, = outputs[entry]
    artifact = emit_ssa_function_to_llvm(module, entry)
    assert artifact.complete, artifact.shortfalls
    assert not artifact.external_slots
    import os

    assert artifact.entropy_plan["identity"] == contract.decide(os.urandom).subject.identity
    assert artifact.entropy_plan["runtime_owner"] == "shell"
    assert not artifact.external_reference_thunks
    assert all(
        occurrence["identity"] != artifact.entropy_plan["identity"]
        for occurrence in module.metadata["shell_io"]["external_reference_occurrences"]
    )
    native = compile_artifact(artifact, directory=tmp_path / "llvm")

    def prepare(draw):
        return prepare_artifact_execution(native, {
            params["x"]: np.array([3., -7., 11.]),
            params["use_random"]: np.array([draw], dtype=np.bool_),
            params["n"]: np.array([2], dtype=np.int64),
        })

    np.testing.assert_array_equal(
        prepare(False).run().buffers[output.id], [6., -14., 22.],
    )
    run = prepare(True)
    a, b = (run.run().buffers[output.id].copy() for _ in range(2))
    for draw in a, b:
        assert draw.shape == (3,) and draw.dtype == np.float64
        assert np.all((0 <= draw) & (draw < 2))
    assert not np.array_equal(a, b)

    # Independent OpenSSL SHA256 / ChaCha20 block zero and NumPy object
    # integers. The first sample at seed 0 was one mantissa unit too low
    # when s0 * 5 wrapped before the right arm of the rotate.
    for seed, numerators in (
        (0, [8073974017121380, 3073113157994281, 1507395063687448]),
        (42, [4711630681581612, 1823318266340252, 8027968160845461]),
    ):
        random.seed(seed)
        expected = np.asarray(numerators, dtype=np.float64) / (1 << 52)
        for _ in range(2):
            np.testing.assert_array_equal(run.run().buffers[output.id], expected)
