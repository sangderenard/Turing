"""A tensor's ``float()`` method is the tensor's, and a mask built with it lowers.

Four programs, each a line of engine_toy's ``drape_relax`` (the cable
relaxation) reduced to what refused or miscompiled on 2026-12-16:

* ``a.float()`` lowered with no refusal to ``Const 0.0; Ret``: the planner's
  structural fold took the call's spelling for the builtin ``float()`` instead
  of reading the callee's SOURCE_PYTHON_IDENTITY cell.
* ``(a > b).float()`` refused "has no settled dtype": ingestion overlaid the
  method as the builtin cast, so its receiver expression was given no node.
* ``q = p.unsqueeze(1)`` inside a loop refused "physical transport
  disagreement": the view's displayed shape was stamped on its storage's row.
* a mask's ``float`` feeding ``min`` / ``unsqueeze`` refused "elementwise span
  input has no matching physical span result": the cast kept its operand's
  ``bool`` descriptor, region expansion then re-recorded it float64 and
  withdrew every shape derived from it.

Each source is compiled through ``lower_ast_source_to_ssa`` with the repository
extraction contract and run natively against the AbstractTensor reference.
"""

from pathlib import Path

import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.common.tensors.numpy_backend import NumPyTensorOperations
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)

ROOT = Path(__file__).resolve().parents[1]
TENSOR = "src.common.tensors.abstraction.AbstractTensor"
N, B = 5, 4

MASK = (
    "    q = p.unsqueeze(1)\n"
    "    inside = ((q > lo).float() * (q < hi).float()).min(dim=2)\n"
)
POINTS = {"p": (N, 3), "lo": (B, 3), "hi": (B, 3), "box_slot": (1, B)}

#: name -> (source, tensor shapes, scalar dtypes)
PROGRAMS = {
    "method_float": (
        "def f(a):\n    return a.float()\n", {"a": (N,)}, {}),
    "compare_receiver_float": (
        "def f(a, b):\n    return (a > b).float()\n", {"a": (N,), "b": (N,)}, {}),
    "sum_receiver_float": (
        "def f(a, b):\n    return (a + b).float()\n", {"a": (N,), "b": (N,)}, {}),
    "mask_times_scalar": (
        "def f(a, b, k):\n    return (a > b).float() * k\n",
        {"a": (N,), "b": (N,)}, {"k": "float64"}),
    "loop_unsqueeze_mask": (
        "def f(p, lo, iterations):\n"
        "    for _ in range(iterations):\n"
        "        q = p.unsqueeze(1)\n"
        "        p = p + (q > lo).float().sum(dim=1)\n"
        "    return p\n",
        {"p": (N, 3), "lo": (B, 3)}, {"iterations": "int64"}),
    "mask_min_then_pick": (
        "def f(p, lo, hi, box_slot, box_miss):\n" + MASK +
        "    order = box_slot * inside + box_miss * (1.0 - inside)\n"
        "    pick = (order <= order.min(dim=1).unsqueeze(1)).float() * inside\n"
        "    return p + pick.sum(dim=1).unsqueeze(1)\n",
        POINTS, {"box_miss": "float64"}),
    "pick_selects_box": (
        "def f(p, lo, hi, box_slot, box_miss):\n" + MASK +
        "    order = box_slot * inside + box_miss * (1.0 - inside)\n"
        "    pick = (order <= order.min(dim=1).unsqueeze(1)).float() * inside\n"
        "    which = pick.unsqueeze(2)\n"
        "    return p + (which * lo).sum(dim=1)\n",
        POINTS, {"box_miss": "float64"}),
}


def _contract(shapes, scalars):
    rows = [{"function": "f", "parameter": name, "storage": "span", "dtype": "float64",
             "rank": len(shape), "shape": list(shape), "python_type": TENSOR}
            for name, shape in shapes.items()]
    rows += [{"function": "f", "parameter": name, "storage": "scalar", "dtype": dtype,
              "rank": 0, "python_type": "builtins.int" if dtype == "int64" else "builtins.float"}
             for name, dtype in scalars.items()]
    return ExtractionContract(
        ROOT / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": rows})


def _values(shapes, scalars):
    rng = np.random.default_rng(7)
    values = {name: np.round(rng.uniform(-1.0, 1.0, shape), 1) for name, shape in shapes.items()}
    if "hi" in values:
        values["hi"] = values["lo"] + 0.9
    if "box_slot" in values:
        values["box_slot"] = np.arange(B, dtype=np.float64)[None]
    values.update({name: (3 if dtype == "int64" else float(B)) for name, dtype in scalars.items()})
    return values


@pytest.mark.parametrize("program", sorted(PROGRAMS))
def test_cast_method_program_runs_natively_like_the_tensor_reference(program, tmp_path):
    source, shapes, scalars = PROGRAMS[program]
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "f", name=f"cast_method_{program}",
        extraction_contract=_contract(shapes, scalars),
        python_bindings={"AbstractTensor": AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        runtime_closure_only=True, progress_bars=False,
    )
    name = exports[0]
    function = module.functions[name]
    artifact = emit_ssa_function_to_llvm(module, name)
    assert artifact.complete, artifact.shortfalls
    native = compile_artifact(artifact, directory=tmp_path / "native")
    values = _values(shapes, scalars)
    ids = dict(function.metadata["parameter_names"])
    feeds = {
        ids[key]: (value.copy() if isinstance(value, np.ndarray)
                   else np.array(value, np.int64 if isinstance(value, int) else np.float64))
        for key, value in values.items()
    }
    execution = prepare_artifact_execution(native, feeds).run()

    def tensor(value):
        return AbstractTensor.get_tensor(np.asarray(value, np.float64), cls=NumPyTensorOperations)

    scope = {"AbstractTensor": AbstractTensor}
    exec(source, scope)
    expected = np.asarray(scope["f"](**{
        key: tensor(value) if isinstance(value, np.ndarray) else value
        for key, value in values.items()
    }).tolist(), np.float64)
    actual = np.asarray(execution.buffers[outputs[name][0].id], np.float64).reshape(expected.shape)
    assert np.array_equal(actual, expected), (actual, expected)
