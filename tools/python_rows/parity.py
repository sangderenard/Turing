"""Lower a scalar callable, emit LLVM, build for the host, and compare with the Python function tick by tick."""
import sys, time, pathlib, faulthandler, shutil
faulthandler.enable()
ROOT = pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np

def lower(text, entry, kinds, name, target=None):
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.extraction_contract import ExtractionContract
    # A bytes port is the compiler's bytes: a rank-1 span of one int64 per byte (as every existing bytes test declares it).
    values = [({"function": entry, "parameter": p, "storage": "span", "dtype": "int64", "rank": 1, "python_type": "builtins.bytes"}
               if k == "bytes" else
               {"function": entry, "parameter": p, "storage": "scalar", "dtype": k, "rank": 0,
                "python_type": "builtins.float" if k == "float64" else "builtins.int"}) for p, k in kinds.items()]
    contract = ExtractionContract(ROOT / "extraction_contracts" / "program_extraction.yaml").with_program_abi(
        {"records": {}, "bindings": [], "values": values})
    return lower_ast_source_to_ssa(text, entry, name=name, source_module=name, extraction_contract=contract,
                                   build_target=target, progress=lambda _: None, progress_bars=False)

def build(module, exports, outputs, directory, optimization="O3"):
    from src.compiler.ssa_llvm_backend import compile_artifact, emit_ssa_function_to_llvm
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    if not artifact.complete:
        raise RuntimeError("LLVM shortfalls: " + "; ".join(f"{s.function}: {s.operation}: {s.reason}" for s in artifact.shortfalls[:6]))
    return compile_artifact(artifact, directory=directory, optimization=optimization)

def runner(module, exports, outputs, built):
    from src.compiler.ssa_llvm_backend import prepare_artifact_execution
    root = module.functions[exports[0]]
    params = dict(root.metadata["parameter_names"])
    outs = [int(v.id) for v in outputs[exports[0]]]
    def call(**kwargs):
        ex = prepare_artifact_execution(built, {params[k]: np.array([v]) for k, v in kwargs.items() if k in params}).run()
        return tuple(np.asarray(ex.buffers[i]).reshape(-1)[0].item() for i in outs)
    call.params, call.outs = params, outs
    return call
