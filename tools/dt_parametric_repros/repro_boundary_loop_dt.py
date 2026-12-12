"""Seconds-long repro of the no-law dt wall: a loop over
tuple(sorted({float(v) for v in event_boundaries if ...})) whose break value
feeds a callee's untyped parameter.  Spelled exactly as run_superstep spells it.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import os as _os
sys.path.insert(0, _os.environ.get("TURING_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))))

from src.compiler.fortran_c_shell import lower_ast_source_to_ssa  # noqa: E402
from src.compiler.extraction_contract import ExtractionContract  # noqa: E402

CONTRACTS = Path(_os.environ.get("TURING_ROOT", _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))) / "extraction_contracts"

SOURCE = '''
from src.common.tensors.abstraction import AbstractTensor


def step(dt, x):
    return AbstractTensor.minimum(dt, x) * 2.0


def window(round_max, dt_init, x, eps: float = 1e-15, event_boundaries: tuple[float, ...] = ()):
    round_max_t = AbstractTensor.tensor(round_max)
    total = AbstractTensor.tensor(0.0)
    dt_cap = AbstractTensor.tensor(dt_init)
    boundary_values = __ITER__
    remainder = round_max_t - total
    dt_try = AbstractTensor.minimum(dt_cap, remainder)
    total_value = float(total.item())
    for boundary in boundary_values:
        if boundary > total_value + eps:
            dt_try = AbstractTensor.minimum(
                dt_try,
                AbstractTensor.tensor(boundary - total_value),
            )
            __BREAK__
    return step(dt_try, x)


def root(round_max, dt_init, x):
    return window(round_max, dt_init, x)
'''


import os
SOURCE = SOURCE.replace('__BREAK__', os.environ.get('BREAK', 'break'))
SOURCE = SOURCE.replace('__ITER__', os.environ.get('ITER', 'tuple(sorted({float(value) for value in event_boundaries if eps < float(value) < float(round_max_t.item()) - eps}))'))


def main() -> int:
    values = [
        {"function": "root", "parameter": name, "storage": "scalar",
         "dtype": "float64", "rank": 0, "python_type": "builtins.float"}
        for name in ("round_max", "dt_init", "x")
    ]
    policy = ExtractionContract(CONTRACTS / "program_extraction.yaml").with_program_abi(
        {"records": {}, "bindings": [], "values": values})
    t0 = time.time()
    try:
        module, outputs, exports = lower_ast_source_to_ssa(
            SOURCE, "root", name="boundary_loop_dt", extraction_contract=policy)
        print(f"LOWERED in {time.time() - t0:.2f}s functions={sorted(module.functions)}", flush=True)
        if _os.environ.get("DUMP"):
            for fname in sorted(module.functions):
                if "window" in fname or "root" in fname:
                    fn = module.functions[fname]
                    print("FN", fname, "args", [a.id for a in fn.args], flush=True)
                    for bname, blk in fn.blocks.items():
                        print(" BLOCK", bname, "->", blk.successors, flush=True)
                        for ins in blk.instrs:
                            callee = ins.attributes.get("callee") or ins.attributes.get("function") or ""
                            print("   ", ins.res.id if ins.res is not None else None, "=", ins.op, [a.id for a in ins.args], callee, flush=True)
        return 0
    except Exception as error:  # noqa: BLE001
        import traceback; traceback.print_exc()
        print(f"FAILED after {time.time() - t0:.2f}s: {type(error).__name__}: {str(error)[:1500]}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
