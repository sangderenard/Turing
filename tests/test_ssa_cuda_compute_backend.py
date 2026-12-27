"""The CUDA probe consumes the normal compiler entry and its planned region."""
from pathlib import Path

import pytest

from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_cuda_compute_backend import emit_ssa_scalar_to_cuda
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
