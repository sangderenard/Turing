"""The CUDA probe consumes the normal compiler entry and its planned region."""
from pathlib import Path

import pytest

from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_cuda_compute_backend import (
    emit_ssa_compute_to_cuda, emit_ssa_scalar_to_cuda,
)
from src.compiler.work_contract import PRESETS, scoped_work_contract


def test_cuda_scalar_probe_uses_the_public_compiler_entry():
    root = Path(__file__).resolve().parents[1]
    with scoped_work_contract(PRESETS["fast"]):
        module, _, exports = lower_ast_source_to_ssa(
            "def law(x: float, y: float) -> float:\n    return x * 2.5 + y\n",
            "law",
            name="cuda_scalar_probe",
            extraction_contract=root / "extraction_contracts/program_extraction.yaml",
            runtime_closure_only=True,
            progress=lambda _: None,
            progress_bars=False,
        )
        entry, = exports
        result = emit_ssa_scalar_to_cuda(module, entry)
        assert len(result.input_names) == 2 and len(result.output_names) == 1
        assert result.compile_flags == ("--fmad=false",)
        assert "nodus_cuda_scalar(in, out);" in result.source
        assert "blockIdx.x * blockDim.x + threadIdx.x" in result.source
        assert "__int128" not in result.source

        with pytest.raises(ValueError, match="block size"):
            emit_ssa_scalar_to_cuda(module, entry, threads=0)

        call, = (i for i in module.functions[entry].blocks["entry"].instrs if i.op == "Call")
        call.args.reverse()
        try:
            with pytest.raises(ValueError, match="forward"):
                emit_ssa_scalar_to_cuda(module, entry)
        finally:
            call.args.reverse()


def test_cuda_compute_emission_reuses_glsl_widths_and_concorded_atomics(tmp_path):
    from src.compiler.extraction_contract import ExtractionContract

    source = """#version 430
    layout(local_size_x = 64) in;
    layout(std430, binding = 0) buffer Counts { uint counts[]; };
    layout(std430, binding = 1) readonly buffer Input { float values[]; };
    layout(std430, binding = 2) buffer Output { float results[]; };
    void main() {
        uint invocation = gl_GlobalInvocationID.x;
        if (invocation >= 2u) return;
        uint old = atomicAdd(counts[0], 1u);
        float result = sqrt(values[invocation]);
        results[old] = 1.0 / result;
    }
    """
    root = Path(__file__).resolve().parents[1]
    span = {"function": "main", "storage": "span", "rank": 1,
            "python_type": "src.common.tensors.abstraction.AbstractTensor"}
    contract = ExtractionContract(
        root / "extraction_contracts/program_extraction.yaml"
    ).with_execution_file(
        root / "extraction_contracts/vehicle_full_native_execution.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": [
        {**span, "parameter": name, "dtype": dtype}
        for name, dtype in (("counts", "uint32"), ("values", "float32"),
                            ("results", "float32"))
    ]})
    module, _, exports = lower_ast_source_to_ssa(
        source, "main", source_language="glsl", extraction_contract=contract,
        progress_bars=False, name=str(tmp_path / "cuda_compute"),
    )
    artifact = emit_ssa_compute_to_cuda(module, exports[0])
    assert dict(zip(artifact.resource_names, artifact.resource_dtypes, strict=True)) == {
        "counts": "uint32", "values": "float32", "results": "float32",
    }
    assert ".fetch_add(" in artifact.source
    assert "cuda::memory_order_seq_cst" in artifact.source
    assert "blockIdx.x * blockDim.x + threadIdx.x" in artifact.source
    assert "sqrtf(" in artifact.source
    assert "turing_validation_error(88u)" not in artifact.source
