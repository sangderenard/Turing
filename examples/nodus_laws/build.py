"""Build a law as the native library a Nodus law worker runs (nodus include/law_worker.h), for this machine or another.

    python examples/nodus_laws/build.py light_sum --id 1001 --target windows-amd64 --target linux-arm64

The law's own source is lowered by ``lower_ast_source_to_ssa`` with its declared shapes, emitted by the LLVM lane and
linked by the bundled toolchain, which cross-builds.  ``<out>/<target>/<law>.dll|.so`` and ``<law>.program.json``: the
entry of ``programs`` that Nodus's ``worker_offer`` takes (``library`` is the file's name; give its path on the worker's
machine).
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
F64 = 2   # NODUS_DTYPE_F64


def build(name: str, program: int, target: str, out: Path):
    from src.common.tensors import AbstractTensor
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.native_law_kernels import _CONTRACTS
    from src.compiler.ssa_llvm_backend import compile_artifact, emit_ssa_function_to_llvm

    law = importlib.import_module(f"nodus_laws.{name}")
    values = [{"function": name, "parameter": parameter, "storage": "span", "dtype": "float64", "rank": len(shape),
               "shape": list(shape), "python_type": "src.common.tensors.abstraction.AbstractTensor"}
              for parameter, shape in law.SHAPES.items()]
    contract = ExtractionContract(_CONTRACTS / "program_extraction.yaml").with_program_abi(
        {"records": {}, "bindings": [], "values": values}
    ).with_execution_file(_CONTRACTS / "vehicle_full_native_execution.yaml")
    module, outputs, exports = lower_ast_source_to_ssa(
        inspect.getsource(getattr(law, name)), name, python_bindings={"AbstractTensor": AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(), name=name, runtime_closure_only=True,
        extraction_contract=contract, build_target=target, progress_bars=False)
    entry = exports[0]
    artifact = emit_ssa_function_to_llvm(module, entry)
    inputs = [int(value.id) for value in module.functions[entry].args]
    results = [int(value.id) for value in outputs[entry]]
    # The worker hands the law its inputs, then its outputs, and no extents.
    if list(artifact.buffer_order) != inputs + results or artifact.extent_order:
        raise RuntimeError(f"{name}: buffers {artifact.buffer_order} extents {artifact.extent_order}, "
                           f"not the inputs {inputs} then the outputs {results}")
    folder = out / target
    built = compile_artifact(artifact, directory=folder / "work", optimization="O3")
    library = folder / f"{name}{'.dll' if target.startswith('windows') else '.so'}"
    shutil.copyfile(built.library_path, library)
    sizes = dict(zip(artifact.buffer_order, artifact.buffer_shapes))
    record = {"id": program, "library": library.name, "entry": artifact.name,
              "inputs": [[F64, [int(n) for n in shape]] for shape in law.SHAPES.values()],
              "outputs": [[F64, [int(n) for n in sizes[i]]] for i in results],
              "concurrent": not artifact.needs_validation_runtime}
    (folder / f"{name}.program.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return library, record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("law")
    parser.add_argument("--id", type=int, required=True)
    parser.add_argument("--target", action="append", required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "nodus_laws")
    args = parser.parse_args()
    for target in args.target:
        began = time.time()
        library, record = build(args.law, args.id, target, args.out)
        print(f"{target}: {library} {library.stat().st_size} bytes, {time.time() - began:.0f} s, {json.dumps(record)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
