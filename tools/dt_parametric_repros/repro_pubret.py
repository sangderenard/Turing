"""dt_controller:310 as the program has it: metrics returned by advance, read in the retry loop."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
ROOT = Path(os.environ.get("TURING_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, str(ROOT))
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa  # noqa: E402
from src.common.dt_system import dt_controller as dc  # noqa: E402
from src.common.tensors.abstraction import AbstractTensor  # noqa: E402
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference  # noqa: E402
sys.path.insert(0, str(ROOT / "examples"))
import llvm_dt_system as dts  # noqa: E402

LOOP = os.environ.get("LOOP", "1") == "1"
FIXED = os.environ.get("FIXED") == "1"
READ = {
    "shape": "int(metrics.pub_exchange_time.shape[0]) > 0",
    "sum": "float(metrics.pub_exchange_time.sum().item()) > 0.0",
    "scalar": "float(metrics.max_vel) > 0.0",
    "fixedspan": "float(metrics.error_channels.sum().item()) > 0.0",
    "statespan": "int(state.pub_exchange_time.shape[0]) > 0",
    "bound": "float(exchange_time_bound(metrics, 0.5, dt)) > 0.0",
    "pubret": "True",
    "pubret3": "True",
    "energy": "_energy_time_limit(metrics, targets)[0] > 0.0",
    "worst": "float(worst_penalty(metrics, 1.0).item()) > 0.0",
    "softany": "bool((metrics.pub_present * metrics.pub_limits_present * (metrics.pub_values > metrics.pub_limits)).any().item())",
    "publish": "True",
    "anyone": "bool(metrics.pub_present.any().item())",
    "prodsum": "float((metrics.pub_present * metrics.pub_limits_present).sum().item()) > 0.0",
    "prodany": "bool((metrics.pub_present * metrics.pub_limits_present).any().item())",
    "judgedany": "bool(judged(metrics).any().item())",
    "tele6": "True",
    "tele2": "True",
    "penal": "float(penalties(metrics).max().item()) > 0.0",
    "penalin": "float(AbstractTensor.where(judged(metrics), metrics.pub_values / AbstractTensor.maximum(metrics.pub_limits, 1e-30), AbstractTensor.zeros_like(metrics.pub_values)).max().item()) > 0.0",
    "where2f": "float(AbstractTensor.where(judged(metrics), metrics.pub_values, metrics.pub_values * 2.0).max().item()) > 0.0",
}[os.environ.get("READ", "shape")]
PUBLISH = os.environ.get("READ") in {"publish", "pubret", "pubret3"}
PUBRET = os.environ.get("READ") == "pubret"
PUBRET3 = os.environ.get("READ") == "pubret3"
BODY = """ok, metrics = advance_pieces(state, dt)
metrics = coerce_metrics(metrics)
has_participants = """ + READ + """
""" + (("adv, dtn = window(1.0, dt)\npublish_window(state, adv, dtn, metrics, 1.0)\n") if PUBRET else ("adv, dtn, m3 = window3(1.0, dt, metrics)\npublish_window(state, adv, dtn, m3, 1.0)\n") if PUBRET3 else "publish_window(state, dt, dt, metrics, 1.0)\n" if PUBLISH else "") + ("state.telemetry[6] = metrics.dt_limit if metrics.dt_limit is not None else 0.0\n" if os.environ.get("READ") == "tele6" else "") + ("state.telemetry[2] = metrics.max_vel\n" if os.environ.get("READ") == "tele2" else "") + """if has_participants:
    total = total + dt
"""
ind = "        " if LOOP else "    "
SOURCE = """
from src.common.tensors.abstraction import AbstractTensor
from src.common.dt_system.dt_controller import Metrics, Targets, coerce_metrics, _energy_time_limit, _restore_type

def window3(round_dt: float, dt, metrics):
    total = AbstractTensor.minimum(AbstractTensor.tensor(dt), AbstractTensor.tensor(round_dt))
    return _restore_type(total, round_dt), _restore_type(total * 0.5, round_dt), metrics


def window(round_dt: float, dt):
    total = AbstractTensor.minimum(AbstractTensor.tensor(dt), AbstractTensor.tensor(round_dt))
    return _restore_type(total, round_dt), _restore_type(total * 0.5, round_dt)
from src.common.dt_system.participants import exchange_time_bound, worst_penalty, judged, penalties

""" + dts.generated_source([]) + ("\n\n" + __import__("inspect").getsource(dts.publish_window) if PUBLISH else "") + """

def root(state, targets, dt: float):
    total = 0.0
""" + ("    while True:\n" if LOOP else "") + "".join(ind + l + "\n" for l in BODY.splitlines()) + (
"""        if total > 1.0 or not has_participants:
            break
""" if LOOP else "") + """    return total
"""


def main() -> int:
    policy = dts.dt_system_contract("root", (), 1 if FIXED else None, 2 if FIXED else None)
    receipt = policy.program_abi.receipt()
    receipt["values"].append({"function": "root", "parameter": "dt", "storage": "scalar", "dtype": "float64",
                              "rank": 0, "python_type": "builtins.float"})
    policy = policy.with_program_abi(receipt)
    t0 = time.time()
    try:
        lower_ast_source_to_ssa(SOURCE, "root", name="shape_call", extraction_contract=policy,
                                runtime_closure_only=True,
                                python_bindings={"AbstractTensor": AbstractTensor, "Metrics": dc.Metrics, "coerce_metrics": dc.coerce_metrics, "Targets": dc.Targets, "_energy_time_limit": dc._energy_time_limit},
                                tensor_ssa_reference=c_backend_repository_ssa_reference())
        print(f"LOWERED in {time.time()-t0:.2f}s", flush=True)
        return 0
    except Exception as error:  # noqa: BLE001
        import traceback as _tb; _tb.print_exc(limit=-8)
        print(f"FAILED after {time.time()-t0:.2f}s: {type(error).__name__}: {str(error)[:3000]}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
