"""A tuple passed to more than one call is still bound by its members.

``_aggregate_binds_by_member`` binds an aggregate whole when it also escapes
into another call, because that callee may change a list.  No callee can
change a tuple.  Studio's ``convex_triangle_sat`` passes its captured
``unit = (x, y, z)`` to ``_dot`` at two call sites; bound whole, ``_dot``
stated no return and the caller's ``low, high = interval(...)`` was refused
as an unresolved host scalar.
"""
from pathlib import Path

import numpy as np
import pytest

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa


TUPLE_TWO_READERS = '''def first(t):
    return t[0]
def second(t):
    return t[1]
def root(n):
    t = (n, 6)
    return first(t) * 10 + second(t)
'''

LIST_SWAP_THEN_HEAD = '''def swap(xs):
    held = xs[0]
    xs[0] = xs[1]
    xs[1] = held
def head(xs):
    return xs[0]
def root(n):
    xs = [n, 6]
    swap(xs)
    return head(xs)
'''


@pytest.mark.parametrize("source, expected, by_member", [
    (TUPLE_TWO_READERS, lambda n: n * 10 + 6, True),
    # The list is the precedent the escape rule was written for: ``swap``
    # changes it, so ``head`` must read the caller's storage, not the display.
    (LIST_SWAP_THEN_HEAD, lambda n: 6, False),
])
def test_native_aggregate_passed_to_two_calls(tmp_path, monkeypatch, source, expected, by_member):
    import src.compiler.glsl_deployment_strategy as strategy
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
    from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm, compile_artifact, prepare_artifact_execution

    decisions = []
    binds = strategy._aggregate_binds_by_member

    def observed(caller_graph, actual_id, callee_graph, parameter, call_id=None):
        answer = binds(caller_graph, actual_id, callee_graph, parameter, call_id)
        if caller_graph.graph.get("function_name") == "root":
            decisions.append(answer)
        return answer

    monkeypatch.setattr(strategy, "_aggregate_binds_by_member", observed)
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": [
        {"function": "root", "parameter": "n", "storage": "scalar", "dtype": "int64", "rank": 0,
         "shape": [], "python_type": "builtins.int"}]})
    module, _, exports = lower_ast_source_to_ssa(
        source, "root", name="aggregate_two_calls", extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False)
    assert decisions and all(answer is by_member for answer in decisions), decisions
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    assert artifact.complete, [str(s) for s in artifact.shortfalls]
    native = compile_artifact(artifact, directory=tmp_path)
    ids = dict(module.functions[exports[0]].metadata["parameter_names"])
    output, = (v.id for b in module.functions[exports[0]].blocks.values()
               for i in b.instrs if str(i.op) == "Ret" for v in i.args)
    for n in (3, 11):
        execution = prepare_artifact_execution(native, {ids["n"]: np.int64(n)}).run()
        assert np.asarray(execution.buffers[output]).item() == expected(n)
