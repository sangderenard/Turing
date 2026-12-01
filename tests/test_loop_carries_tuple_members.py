"""A tuple a retained loop rebinds is carried by its members.

Studio's ``convex_triangle_sat`` keeps ``best_normal = (zero, zero, zero)``
and rebinds it every iteration to a display of three ``T.where`` values that
read ``best_normal[k]``.  The loop carried the pair of the two tuple displays;
a display is no instruction, so the carried update had no producer in the
body ("carried update value 33 has no producer inside the loop body").  The
reducer now carries one binding ``name[k]`` per member, as it carries a
record field ``name.field``.

A second defect stood behind the whole-tuple read after the loop, and is in
untouched main for plain scalars too: a display of loop-carried values after
the loop (``return depth, (b0, b1, b2)``) published its immutable layout's
body values as the return surface.  The return surface now follows each
member through the continuation the port materialization recorded.
"""
from pathlib import Path
import types

import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa


HEAD = """
def root(points, n):
    zero = points[0,0] * 0.0
    best_depth = zero + 1.0e30
"""
TUPLE_LOOP = """    best = (zero, zero + 1.0, zero + 2.0)
    for index in range(RANGE):
        depth = points[index,0] + points[index,1]
        take = depth < best_depth
        best_depth = T.where(take, depth, best_depth)
        best = (T.where(take, points[index,0], best[0]),
                T.where(take, points[index,1], best[1]),
                T.where(take, points[index,2], best[2]))
"""
SCALAR_LOOP = """    b0 = zero
    b1 = zero + 1.0
    b2 = zero + 2.0
    for index in range(RANGE):
        depth = points[index,0] + points[index,1]
        take = depth < best_depth
        best_depth = T.where(take, depth, best_depth)
        b0 = T.where(take, points[index,0], b0)
        b1 = T.where(take, points[index,1], b1)
        b2 = T.where(take, points[index,2], b2)
"""
CASES = {
    # The reproduction: the tuple is read whole after the loop.
    "whole": HEAD + TUPLE_LOOP + "    return best_depth, best\n",
    # ``convex_triangle_sat``'s own return shape: the tuple inside a display.
    "inside_display": HEAD + TUPLE_LOOP + (
        "    result = (best_depth > 0.0, best, best_depth)\n    return result\n"
    ),
    "members": HEAD + TUPLE_LOOP + "    return best_depth, best[0], best[1], best[2]\n",
    "unpacked": HEAD + TUPLE_LOOP + "    a, b, c = best\n    return best_depth, c, a, b\n",
    # Each member's next value reads the OTHER member's previous value.
    "swap": HEAD + """    best = (zero, zero + 1.0)
    for index in range(RANGE):
        best = (best[1] + points[index,0], best[0])
    return best
""",
    # One member is rebound to itself: it is not carried and keeps its value.
    "one_member_unchanged": HEAD + """    best = (zero, zero + 1.0, zero + 2.0)
    for index in range(RANGE):
        best = (best[0] + points[index,0], best[1], best[2] * 0.5)
    return best_depth, best
""",
    # A read after the rebinding is this iteration's member, not the header's.
    "read_after_rebinding": HEAD + """    best = (zero, zero + 1.0)
    total = zero
    for index in range(RANGE):
        best = (best[0] + points[index,0], best[1] * 0.5)
        total = total + best[0] * best[1]
    return total, best
""",
    # The older defect alone: carried scalars in a display after the loop.
    "scalars_in_display": HEAD + SCALAR_LOOP + "    return best_depth, (b0, b1, b2)\n",
}


def _contract():
    return ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({"records": {}, "bindings": [], "values": [
        {"function": "root", "parameter": "points", "storage": "span",
         "dtype": "float64", "rank": 2, "shape": [8, 3],
         "python_type": "src.common.tensors.abstraction.AbstractTensor"},
        {"function": "root", "parameter": "n", "storage": "scalar",
         "dtype": "int64", "rank": 0, "shape": [], "python_type": "builtins.int"},
    ]})


def _lower(source, name):
    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )

    return lower_ast_source_to_ssa(
        source, "root", name=name, extraction_contract=_contract(),
        python_bindings={"T": AbstractTensor}, runtime_closure_only=True,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )


def _flatten(value):
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _flatten(item)
    else:
        yield float(value)


POINTS = (
    np.arange(24, dtype=np.float64).reshape(8, 3) - 11.0,
    (np.arange(24, dtype=np.float64).reshape(8, 3) - 11.0)[::-1].copy(),
    np.random.default_rng(7).standard_normal((8, 3)),
)


@pytest.mark.parametrize("trips", ["8", "n"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_native_loop_carried_tuple_equals_python(tmp_path, case, trips):
    from src.compiler.ssa_llvm_backend import (
        compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
    )

    source = CASES[case].replace("RANGE", trips)
    module, _outputs, exports = _lower(source, f"carried_tuple_{case}_{trips}")
    function = module.functions[exports[0]]
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    assert artifact.complete, [str(item) for item in artifact.shortfalls]
    native = compile_artifact(artifact, directory=tmp_path)
    ids = dict(function.metadata["parameter_names"])
    returned = [
        value
        for block in function.blocks.values()
        for instruction in block.instrs if str(instruction.op) == "Ret"
        for value in instruction.args
    ]
    scope = {"T": types.SimpleNamespace(where=np.where)}
    exec(source, scope)
    # A static trip count leaves ``n`` unread; zero trips must return the
    # entry members, one trip the first iteration's.
    counts = (8,) if trips == "8" else (0, 1, 5, 8)
    for points in POINTS:
        for count in counts:
            feeds = {ids["points"]: points}
            if "n" in ids:
                feeds[ids["n"]] = np.int64(count)
            execution = prepare_artifact_execution(native, feeds).run()
            actual = [
                float(np.asarray(execution.buffers[value.id]).reshape(-1)[0])
                for value in returned
            ]
            expected = list(_flatten(scope["root"](points, count)))
            assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes(), (
                case, trips, count, actual, expected,
            )


def test_tuple_carried_by_member_binds_each_member(monkeypatch):
    """The loop's carried bindings are the members, and the name is not one."""

    import src.compiler.glsl_deployment_strategy as planner

    observed = []
    fold = planner._fold_callsite_structural_values

    def recording(graph, *args, **kwargs):
        result = fold(graph, *args, **kwargs)
        if graph.G.graph.get("function_name") == "root":
            for _node, data in graph.G.nodes(data=True):
                carried = (data.get("attributes") or {}).get("loop_carried_bindings")
                if carried:
                    observed.append(set(carried))
        return result

    monkeypatch.setattr(planner, "_fold_callsite_structural_values", recording)
    _lower(CASES["whole"].replace("RANGE", "8"), "carried_tuple_bindings")
    assert observed
    assert all(
        names == {"best_depth", "best[0]", "best[1]", "best[2]"}
        for names in observed
    ), observed


def test_tuple_read_whole_in_its_loop_keeps_the_name_carried():
    """Outside the stated shape nothing changes: a whole read of the tuple
    inside the loop leaves the name carried, and that is still refused."""

    from src.compiler.precompile_to_ssa import SSALoweringIncompleteError

    source = HEAD + """    best = (zero, zero + 1.0)
    held = zero
    for index in range(8):
        previous = best
        held = held + previous[0]
        best = (best[0] + points[index,0], best[1] * 0.5)
    return held, best
"""
    with pytest.raises((SSALoweringIncompleteError, ValueError)):
        _lower(source, "carried_tuple_whole_read")
