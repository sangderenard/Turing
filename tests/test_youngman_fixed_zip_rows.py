"""Exact resident columns for fixed reads of a whole zip row."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.compiler.fortran_c_shell import lower_ast_source_to_ssa


CONTRACT = Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
SOURCE = """
def root(n: int):
    edge_midpoints = [101, 102, 103]
    active_edges = []
    for edge_idx in range(4):
        v1 = int(edge_idx)
        v2 = int(2 * edge_idx + 10)
        if edge_idx < n:
            active_edges.append((v1, v2))
    total = 0
    for midpoint, edge in zip(edge_midpoints, active_edges):
        total = total + edge[0] - edge[1]
    return total
"""


def lower(source):
    return lower_ast_source_to_ssa(
        source, "root", name="fixed_zip_rows",
        extraction_contract=str(CONTRACT), progress=lambda _: None,
    )


@pytest.fixture(scope="module")
def selected_rows():
    module, outputs, exports = lower(SOURCE)
    name, = exports
    root = module.functions[name]
    instructions = tuple(
        item for block in root.blocks.values() for item in block.instrs
    )
    selected_blocks = tuple(
        (block, item) for block in root.blocks.values() for item in block.instrs
        if item.op == "GetElementPtr" and item.attributes.get("binding") == "ssa_sequence_row_load"
    )
    (body,) = {block.name for block, _item in selected_blocks}
    addresses = tuple(item for _block, item in selected_blocks)
    assert len(addresses) == 2
    addresses = tuple(sorted(addresses, key=lambda item: item.attributes["column"]))
    assert tuple(item.attributes["column"] for item in addresses) == (0, 1)
    sequence = addresses[0].attributes["sequence_id"]
    assert addresses[1].attributes["sequence_id"] == sequence
    descriptor = module.sequence_tables[name].by_id(sequence)
    assert tuple(item.args[0].id for item in addresses) == descriptor.column_value_ids
    index = addresses[0].args[1].id
    assert addresses[1].args[1].id == index
    (header, phi), = (
        (block, item) for block in root.blocks.values() for item in block.instrs
        if item.op == "Phi" and item.res.id == index
    )
    assert phi.attributes["source_name"] == f"iteration_{phi.attributes['source_loop_node_id']}"
    branch = header.instrs[-1]
    assert branch.op == "CondBr" and branch.attributes["true_target"] == body
    assert any(item.op == "Lt" and item.res.id == branch.args[0].id and item.args[0].id == index
               for item in header.instrs)
    assert all(item.attributes.get("binding") != "nested_row_projection" for item in instructions)
    return module, name, dict(root.metadata["parameter_names"])["n"], outputs[name][0].id


@pytest.mark.parametrize("backend", ("llvm", "c"))
def test_fixed_zip_reads_match_python_with_live_ordered_columns(selected_rows, backend, tmp_path):
    module, name, argument, output = selected_rows
    if backend == "llvm":
        from src.compiler.ssa_llvm_backend import (
            compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
        )

        emitted = emit_ssa_function_to_llvm(module, name)
        assert emitted.complete, emitted.shortfalls
        artifact = compile_artifact(emitted, directory=tmp_path)
        prepare = lambda feeds: prepare_artifact_execution(artifact, feeds)
    else:
        from src.compiler.ssa_c_backend import emit_ssa_to_c

        emitted = emit_ssa_to_c(module, name)
        assert emitted.complete, emitted.shortfalls
        emitted.compile(tmp_path)
        prepare = emitted.prepare_execution
    namespace = {}
    exec(SOURCE, namespace)
    for n in (0, 1, 3, 4):
        actual = prepare({argument: np.asarray([n], dtype=np.int64)}).run().buffers[output]
        assert actual.item() == namespace["root"](n)


@pytest.mark.parametrize("source", (
    SOURCE.replace("edge[1]", "edge[2]"),
    SOURCE.replace("    return total", "    return total + edge[0]"),
    SOURCE.replace("    for midpoint, edge", "    escaped = []\n    for midpoint, edge").replace(
        "    return total", "        escaped.append(edge)\n    return total + len(escaped)",
    ),
    SOURCE.replace("    return total", "        active_edges.append((int(n), int(n + 3)))\n    return total"),
), ids=("wrong-ordinal", "post-loop", "whole-row-escape", "append-while-reading"))
def test_fixed_zip_declines_unsupported_row_uses(source):
    with pytest.raises(ValueError, match=r"Indexed in function 'root'.*no settled dtype"):
        lower(source)


def test_fixed_zip_requires_two_scalar_resident_arenas(monkeypatch):
    from src.compiler.precompile_to_ssa import _ControlSSABuilder

    original = _ControlSSABuilder.lower_loop
    damaged = []

    def damage(self, loop, *, path):
        for sequence, _result, induction, ordinal in self.program.projected_iterable_bindings:
            if induction != loop.induction or ordinal != 1:
                continue
            descriptor = self.sequence_descriptors[sequence]
            assert descriptor.column_shapes == ((), ())
            self.sequence_descriptors[sequence] = replace(descriptor, column_shapes=((), (2,)))
            damaged.append(sequence)
            break
        return original(self, loop, path=path)

    monkeypatch.setattr(_ControlSSABuilder, "lower_loop", damage)
    with pytest.raises(ValueError, match="projected integer pair requires its two live resident columns"):
        lower(SOURCE)
    assert len(damaged) == 1
