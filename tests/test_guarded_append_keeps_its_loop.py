"""A guarded append has no member per iteration; its loop stays retained."""

from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.compiler import loop_composer
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa


GUARDED = """
def root(vertex_offsets: AbstractTensor, n: int):
    rows = []
    for idx in range(4):
        if idx < n:
            rows.append(vertex_offsets[idx] * 2.0)
    return AbstractTensor.mean(AbstractTensor.stack(rows), dim=0)
"""
GUARDED_INDEXED = GUARDED.replace(
    "    return AbstractTensor.mean(AbstractTensor.stack(rows), dim=0)",
    "    return rows[0] + rows[1]",
)
ALWAYS = """
def root(vertex_offsets: AbstractTensor, n: int):
    rows = []
    for idx in range(4):
        rows.append(vertex_offsets[idx] * (2.0 + n))
    return AbstractTensor.mean(AbstractTensor.stack(rows), dim=0)
"""
BRANCHED_VALUE = """
def root(vertex_offsets: AbstractTensor, n: int):
    rows = []
    for idx in range(4):
        if idx < n:
            scale = 2.0
        else:
            scale = 3.0
        rows.append(vertex_offsets[idx] * scale)
    return AbstractTensor.mean(AbstractTensor.stack(rows), dim=0)
"""
# Integer-valued rows: every product, the four-row sum and its quarter are
# exact, so the native result and the reference agree bit for bit whatever
# order the mean adds in.
VERTICES = np.arange(12.0, dtype=np.float64).reshape(4, 3) - 5.0


def lower(monkeypatch, source, *, native=False):
    """Lower through the public entry, recording every publication answer."""

    answers = []
    original = loop_composer.local_append_publication

    def observe(graph, loop, effect):
        answer = original(graph, loop, effect)
        answers.append(answer)
        return answer

    monkeypatch.setattr(loop_composer, "local_append_publication", observe)
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [{
            "function": "root", "parameter": "vertex_offsets",
            "storage": "span", "dtype": "float64", "rank": 2, "shape": [4, 3],
            "python_type": "src.common.tensors.abstraction.AbstractTensor",
        }],
    })
    options = {}
    if native:
        from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
            c_backend_repository_ssa_reference,
        )

        options["tensor_ssa_reference"] = c_backend_repository_ssa_reference()
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", name="guarded_append", extraction_contract=contract,
        python_bindings={"AbstractTensor": AbstractTensor},
        progress=lambda _: None, progress_bars=False, **options,
    )
    (name,) = exports
    return module, name, outputs[name][0].id, answers


@pytest.mark.parametrize("source", (GUARDED, GUARDED_INDEXED), ids=("stack", "indexed"))
def test_guarded_append_is_not_published_as_one_member_per_iteration(monkeypatch, source):
    module, name, _output, answers = lower(monkeypatch, source)
    assert answers and all(answer is None for answer in answers)
    root = module.functions[name]
    # The guard's operand is still an input of the lowered program, and the
    # list is a resident sequence the retained loop appends to.
    assert "n" in dict(root.metadata["parameter_names"])
    assert module.sequence_tables[name].sequences


@pytest.mark.parametrize("source,scales", (
    (ALWAYS, lambda n: [2.0 + n] * 4),
    (BRANCHED_VALUE, lambda n: [2.0 if idx < n else 3.0 for idx in range(4)]),
), ids=("always", "branched-value"))
def test_unconditional_append_still_unrolls_and_matches(monkeypatch, tmp_path, source, scales):
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    module, name, output, answers = lower(monkeypatch, source, native=True)
    assert any(answer is not None for answer in answers)
    emitted = emit_ssa_function_to_llvm(module, name)
    assert emitted.complete, [str(item) for item in emitted.shortfalls]
    artifact = compile_artifact(emitted, directory=tmp_path)
    ids = dict(module.functions[name].metadata["parameter_names"])
    for n in range(5):
        expected = (VERTICES * np.asarray(scales(n))[:, None]).sum(axis=0) / 4.0
        actual = np.asarray(prepare_artifact_execution(artifact, {
            ids["vertex_offsets"]: VERTICES, ids["n"]: np.asarray([n], dtype=np.int64),
        }).run().buffers[output])
        assert actual.tobytes() == expected.tobytes(), (n, actual, expected)
