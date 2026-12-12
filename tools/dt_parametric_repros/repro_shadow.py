"""Seconds-long repro: the real STController.pi_update called from a root with
the contract's STController record (dt_min/dt_max optional)."""
from __future__ import annotations
import inspect, os, sys, time
from pathlib import Path
sys.path.insert(0, os.environ.get("TURING_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa  # noqa: E402
from src.compiler.extraction_contract import ExtractionContract  # noqa: E402
from src.common.dt_system import dt_controller as dc  # noqa: E402
from src.common.tensors.abstraction import AbstractTensor  # noqa: E402
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference  # noqa: E402
ROOT = Path(os.environ.get("TURING_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

SOURCE = """
from src.common.tensors.abstraction import AbstractTensor
from src.common.dt_system.shadow import shadow_dt_limit


def root(ctrl, a, b, flag: bool):
    out = shadow_dt_limit(a, b, 4.0)
    if out is None:
        return a
    return out
"""
if os.environ.get("TENSOR"):
    SOURCE = """
from src.common.tensors.abstraction import AbstractTensor


def root(ctrl, a, b, flag: bool):
    return float(a) * float(AbstractTensor.tensor(4.0).log().item()) / float(AbstractTensor.tensor(b).log().item())
"""


def main() -> int:
    base = ExtractionContract(ROOT / "extraction_contracts" / "program_extraction.yaml")
    records = {"STController": base.program_abi.receipt()["records"]["STController"]} if base.program_abi else None
    values = [{"function": "root", "parameter": n, "storage": "scalar", "dtype": "float64",
               "rank": 0, "python_type": "builtins.float"} for n in ("a", "b")]
    values.append({"function": "root", "parameter": "flag", "storage": "scalar", "dtype": "bool",
                   "rank": 0, "python_type": "builtins.bool"})
    abi = {"records": records, "bindings": [{"function": "root", "parameter": "ctrl", "record": "STController"}],
           "values": values}
    policy = base.with_program_abi(abi)
    t0 = time.time()
    try:
        module, _o, _e = lower_ast_source_to_ssa(SOURCE, "root", name="shadow_repro", extraction_contract=policy, runtime_closure_only=True,
            python_bindings={"AbstractTensor": AbstractTensor, "STController": dc.STController},
            tensor_ssa_reference=c_backend_repository_ssa_reference())
        print(f"LOWERED in {time.time()-t0:.2f}s", flush=True)
        if os.environ.get("DUMP"):
            for fname in sorted(module.functions):
                if ("pi_update" not in fname and "root" not in fname) or "planned_region" in fname:
                    continue
                fn = module.functions[fname]
                print("FN", fname, "args", [a.id for a in fn.args], flush=True)
                for bname, blk in fn.blocks.items():
                    print(" BLOCK", bname, "->", blk.successors, flush=True)
                    for ins in blk.instrs:
                        callee = ins.attributes.get("callee") or ins.attributes.get("function") or ""
                        print("   ", ins.res.id if ins.res is not None else None, "=", ins.op, [a.id for a in ins.args], str(callee).rsplit("__", 1)[-1], flush=True)
        return 0
    except Exception as error:  # noqa: BLE001
        print(f"FAILED after {time.time()-t0:.2f}s: {type(error).__name__}: {str(error)[:1500]}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
