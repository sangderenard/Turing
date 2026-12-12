"""Seconds-long repro of pi_update's tail: a name bound under `if g is not None:`
and read again under the same guard inside a later `if osc:`."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
sys.path.insert(0, os.environ.get("TURING_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa  # noqa: E402
from src.compiler.extraction_contract import ExtractionContract  # noqa: E402
ROOT = Path(os.environ.get("TURING_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
SOURCE = '''
from src.common.tensors.abstraction import AbstractTensor


def tail(dt_new, osc: bool, dt_min=None):
    if dt_min is not None:
        dt_min_t = dt_min if isinstance(dt_min, AbstractTensor) else AbstractTensor.tensor(dt_min)
        dt_new = AbstractTensor.maximum(dt_new, dt_min_t)
    if osc:
        dt_new = dt_new * 0.5
        if dt_min is not None:
            dt_new = AbstractTensor.maximum(dt_new, dt_min_t)
    return dt_new


def root(x, flag: bool, lo):
    return tail(AbstractTensor.tensor(x), flag, __DTMIN__)
'''
def main() -> int:
    variant = os.environ.get("DTMIN", "None")
    source = SOURCE.replace("__DTMIN__", variant)
    values = [{"function": "root", "parameter": n, "storage": "scalar", "dtype": "float64",
               "rank": 0, "python_type": "builtins.float", **({"optional": True} if (n == "lo" and os.environ.get("OPT")) else {})} for n in ("x", "lo")]
    values.append({"function": "root", "parameter": "flag", "storage": "scalar", "dtype": "bool",
                   "rank": 0, "python_type": "builtins.bool"})
    policy = ExtractionContract(ROOT / "extraction_contracts" / "program_extraction.yaml").with_program_abi(
        {"records": {}, "bindings": [], "values": values})
    t0 = time.time()
    try:
        module, _o, _e = lower_ast_source_to_ssa(source, "root", name="guarded_rebind", extraction_contract=policy)
        print(f"LOWERED {variant} in {time.time()-t0:.2f}s {sorted(module.functions)}", flush=True)
        return 0
    except Exception as error:  # noqa: BLE001
        print(f"FAILED {variant} after {time.time()-t0:.2f}s: {type(error).__name__}: {str(error)[:1500]}", flush=True)
        return 1
if __name__ == "__main__":
    raise SystemExit(main())
