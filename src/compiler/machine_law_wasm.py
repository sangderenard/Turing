"""One law stage's equations compiled to the web's WebAssembly.

The machine product's web target compiles every stage of every kind from its
origin law file through here (and engine_toy's single-scope page from its
module's equations): the Turing compiler's symbolic lowering
(`compile_sympy_equations`) and scalar Wasm emitter under the deploy contract
with the `continuous` solver, and, for a stage run over many rows a call, the
same law as an AbstractTensor program lowered whole by the source compiler
(`lower_ast_source_to_ssa`) under a batch contract into one Wasm core.

    compile_law_wasm(equations, stem, *, rows, recurrence, batch_rows, out)
        -> the stage's manifest entry; files under out/stages/
"""
from __future__ import annotations

import ast
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Sequence


def _law_return(source: str, name: str):
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == name)
    returned = next(node for node in ast.walk(function) if isinstance(node, ast.Return)).value
    return function, (returned.elts if isinstance(returned, ast.Tuple) else [returned])


def returned_names(source: str, name: str) -> list[str | None]:
    """The temporaries the AbstractTensor source returns, in output order."""
    return [node.id if isinstance(node, ast.Name) else None for node in _law_return(source, name)[1]]


def literal_outputs(source: str, name: str, returned, outputs) -> dict[str, float]:
    """Outputs the law reduces to a literal: they have no value id."""
    function, _ = _law_return(source, name)
    literals = {node.targets[0].id: float(node.value.value) for node in function.body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Constant)
                and type(node.value.value) in (int, float)}
    return {o: literals[t] for t, o in zip(returned, outputs) if t in literals}


def compile_law_wasm(equations: Sequence[Any], stem: str, *, rows: str, recurrence: bool,
                     batch_rows: int | None, out: str | Path, name: str | None = None) -> dict[str, Any]:
    """Compile `equations` (one stage, SymPy Eq) to Wasm under `out`/stages as
    `stem`: the scalar module (one row a call) and, when `batch_rows`, the
    batch core over that many rows. `name` is the compiled function's name
    (the stage's; `stem` when omitted). Returns the manifest entry."""
    from .fortran_c_shell import lower_ast_source_to_ssa
    from .native_law_kernels import batch_contract
    from .ssa_wasm_backend import emit_ssa_function_to_wasm, emit_ssa_module_to_wasm_core
    from .symbolic_equation_compiler import compile_sympy_equations
    from .vehicle_python_compilation import symbolic_abstract_tensor_source
    from .wasm_core_product import core_contract
    from .work_contract import PRESETS, scoped_work_contract
    from ..common.tensors import AbstractTensor
    from ..common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from ..common.tensors.extended_precision import Precision

    from ..common.tensors.symbolic_linalg import LinearSolve, LinearSolveComponent

    out = Path(out)
    (out / "stages").mkdir(parents=True, exist_ok=True)
    name = name or stem
    started = time.time()
    # A law that declares AbstractTensor linear algebra (a power strip's
    # nodal solve) has no one-row scalar module: the scalar emitter holds
    # numbers, not matrices. It is run only as its batch core, so it must be
    # a batched stage.
    tensor_algebra = any(e.rhs.atoms(LinearSolve, LinearSolveComponent) for e in equations)
    if tensor_algebra and (recurrence or not batch_rows):
        raise ValueError(f"{stem}: a law with a declared linear solve runs only as a batch core; "
                         "it cannot be a sample-by-sample stage")
    # The law's identity pass (reduce_constant_exponent_pow) reads the active
    # contract: compile under the deploy contract the Wasm is emitted with,
    # or square roots and half-integer powers stay pow cores.
    with scoped_work_contract(PRESETS["deploy"]):
        compiled = compile_sympy_equations(tuple(equations), name=name, dtype="float64")
    # what one row is (a beam sample, a texel), and whether the rows must
    # run one after another (the stage keeps state)
    entry = {"stage": name, "rows": rows, "recurrence": recurrence}
    if not tensor_algebra:
        artifact = emit_ssa_function_to_wasm(
            compiled.module, compiled.function.name, work_contract="deploy", trig_solver="continuous",
        )
        if not artifact.complete:
            raise RuntimeError(f"{stem}: {[s.reason for s in artifact.shortfalls]}")
        (out / "stages" / f"{stem}.wasm").write_bytes(artifact.binary)
        entry.update({
            "file": f"stages/{stem}.wasm",
            "entry": artifact.name,
            "inputs": [[n, o] for n, o in zip(artifact.input_names, artifact.input_offsets)],
            "outputs": [[n, o] for n, o in zip(artifact.output_names, artifact.output_offsets)],
            "bytes": len(artifact.binary),
            "sha256": hashlib.sha256(artifact.binary).hexdigest(),
        })
        print(f"{stem}: {len(artifact.binary)} B in {time.time() - started:.1f}s", flush=True)
    if batch_rows:
        started = time.time()
        fname = compiled.function.name
        with scoped_work_contract(PRESETS["deploy"]):
            source = symbolic_abstract_tensor_source(compiled, fname)
            module, _lowered, exports = lower_ast_source_to_ssa(
                source, fname,
                python_bindings={"AbstractTensor": AbstractTensor, "Precision": Precision},
                tensor_ssa_reference=c_backend_repository_ssa_reference(),
                name=fname, runtime_closure_only=True, progress_bars=False,
                extraction_contract=batch_contract(
                    fname, tuple(compiled.function.metadata["argument_names"]), batch_rows),
            )
            core = emit_ssa_module_to_wasm_core(module, exports[0], entry_name=exports[0])
        if not core.complete:
            raise RuntimeError(f"{stem} batch: {[s.reason for s in core.shortfalls]}")
        contract = core_contract(core, module, exports[0])
        # The source returns compiler temporaries; name them by position.
        named = dict(module.functions[exports[0]].metadata.get("named_outputs") or ())
        returned = returned_names(source, fname)
        law_outputs = tuple(compiled.function.metadata["output_names"])
        ids = {int(named[t]): o for t, o in zip(returned, law_outputs) if t in named}
        contract["outputs"] = []
        for parameter in contract["parameters"]:
            if parameter["role"] == "output":
                parameter["name"] = ids[int(parameter["value_id"])]
                contract["outputs"].append(parameter["name"])
        contract["constant_outputs"] = literal_outputs(source, fname, returned, law_outputs)
        # An output the law passes through from an input is read from that
        # input's column (core_contract's aliased_outputs).
        arguments = tuple(compiled.function.metadata["argument_names"])
        contract["aliases"] = {o: t for t, o in zip(returned, law_outputs) if t in arguments}
        if sorted(contract["aliases"].values()) != sorted(
                a["input"] for a in contract.get("aliased_outputs", ())):
            raise RuntimeError(f"{stem} batch: pass-through outputs {contract['aliases']} "
                               f"disagree with the core's {contract.get('aliased_outputs')}")
        contract["rows"] = batch_rows
        (out / "stages" / f"{stem}.batch.wasm").write_bytes(core.binary)
        (out / "stages" / f"{stem}.batch.abi.json").write_text(json.dumps(contract, indent=1))
        entry["batch"] = {"module": f"stages/{stem}.batch.wasm",
                          "abi": f"stages/{stem}.batch.abi.json", "rows": batch_rows,
                          "bytes": len(core.binary),
                          "sha256": hashlib.sha256(core.binary).hexdigest()}
        print(f"{stem} batch: {len(core.binary)} B, {batch_rows} rows, "
              f"{contract['reserved_bytes']} B reserved, {time.time() - started:.1f}s", flush=True)
    return entry


__all__ = ["compile_law_wasm", "literal_outputs", "returned_names"]
