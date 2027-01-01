"""Loop bounds follow a resident sequence, even when its birth is a literal."""

import ast

import numpy as np
import pytest

from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import concordance_report
from src.compiler.loop_composer import LoopComposer, LoopStrategy
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


def test_mutated_display_is_not_a_static_iteration_domain(monkeypatch):
    class Observed(Exception):
        pass

    original = LoopComposer.discover

    def observe(self, graph):
        plans = original(self, graph)
        domains = {
            graph.G.nodes[plan.loop.node_id]["expr_obj"].iter.id: plan
            for plan in plans
            if isinstance(graph.G.nodes[plan.loop.node_id]["expr_obj"], ast.comprehension)
            and isinstance(graph.G.nodes[plan.loop.node_id]["expr_obj"].iter, ast.Name)
        }
        if not {"pairs", "ranked", "permuted", "unchanged"} <= domains.keys():
            return plans
        for name in ("pairs", "ranked", "permuted"):
            assert domains[name].loop.trip_count is None, name
            assert domains[name].loop.iterable_constant is None
            assert domains[name].strategy not in {LoopStrategy.CONSTANT, LoopStrategy.UNROLL}
        assert domains["unchanged"].loop.trip_count == 0
        assert domains["unchanged"].strategy == LoopStrategy.CONSTANT
        raise Observed

    monkeypatch.setattr(LoopComposer, "discover", observe)
    with pytest.raises(Observed):
        lower_ast_source_to_ssa(
            """
def root(n: int):
    pairs = []
    ranked = []
    permuted = [8, 3]
    unchanged = []
    for i in range(n):
        pairs.append((i, i + 1))
    labels = [a + b for a, b in pairs]
    for label, pair in zip(labels, pairs):
        ranked.append((label, pair))
    ranked.sort(key=lambda row: row[0])
    ordered = [value for _, value in ranked]
    permuted.sort()
    second = [entry for entry in permuted]
    empty = [value for value in unchanged]
    return len(ordered) + len(empty) + second[0]
""", "root", name="mutated_iteration_domains",
            extraction_contract="extraction_contracts/program_extraction.yaml",
            progress=lambda _: None, progress_bars=False,
        )


def test_native_loop_reads_the_current_sequence(tmp_path):
    module, outputs, exports = lower_ast_source_to_ssa(
        """
def root(n: int):
    values = []
    for index in range(n):
        values.append(index + 1)
    result = 0
    for digit in values:
        result = result * 10 + digit
    return result
""", "root", name="current_sequence_iteration",
        extraction_contract="extraction_contracts/program_extraction.yaml",
        progress=lambda _: None, progress_bars=False,
    )
    report = concordance_report(module)
    assert report.splitlines()[0].endswith(", 0 finding(s)"), report
    assert not any(
        (instruction.attributes or {}).get("external_reference")
        for function in module.functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
    )
    entry, = exports
    parameter = dict(module.functions[entry].metadata["parameter_names"])["n"]
    output, = outputs[entry]
    emitted = emit_ssa_function_to_llvm(module, entry)
    assert emitted.complete, emitted.shortfalls
    native = compile_artifact(emitted, directory=tmp_path / "llvm")
    for count, expected in ((0, 0), (1, 1), (4, 1234)):
        actual = prepare_artifact_execution(
            native, {parameter: np.array([count], dtype=np.int64)},
        ).run()
        assert actual.buffers[output.id].item() == expected
