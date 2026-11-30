"""Native checks for two positional pools under one table owner."""
from dataclasses import replace

import ctypes
import numpy as np
import pytest

from src.compiler.ir_sequence_tables import (
    lower_positional_sequence_append_with_child_copy,
    lower_sequence_allocate,
    lower_sequence_append,
)
from src.compiler.ssa_heap_allocation import heap_release
from src.compiler.ssa_record_return_state import map_sequence_descriptor
from src.transmogrifier.ssa import (
    BasicBlock, Function, IRModule, Instr, SSAChildTablePoolDescriptor,
    SSASequenceCapacityPolicy, SSASequenceDescriptor, SSAValue, sequence_member_roles,
)


def descriptors():
    pools = tuple(
        SSAChildTablePoolDescriptor(
            ordinal, (base,), base + 1, base + 2, base + 3,
            shape_value_id=base + 4, rank_value_id=base + 5, shape_stride_value_id=base + 6,
            column_dtypes=("int64",), key_columns=(),
        )
        for ordinal, base in enumerate((20, 40))
    )
    table = SSASequenceDescriptor(
        1, (10, 11), 2, 3, column_dtypes=("int64", "int64"),
        capacity_policy=SSASequenceCapacityPolicy.DYNAMIC,
        heap_owner_value_id=6, positional_child_pools=pools,
    )
    sources = tuple(
        SSASequenceDescriptor(base, (base,), base + 1, base + 2,
                              column_dtypes=("int64",), writable=False)
        for base in (60, 70)
    )
    return table, sources


def test_ordinals_and_frame_mappings_are_exact():
    table, sources = descriptors()
    with pytest.raises(ValueError, match="exact row ordinals"):
        replace(table, positional_child_pools=tuple(reversed(table.child_pools)))
    with pytest.raises(ValueError, match="disjoint"):
        second = replace(table.child_pools[1], length_value_id=21)
        replace(table, positional_child_pools=(table.child_pools[0], second))
    with pytest.raises(ValueError, match="disjoint readonly"):
        lower_positional_sequence_append_with_child_copy(table, (sources[0], sources[0]))
    with pytest.raises(ValueError, match="disjoint readonly"):
        lower_positional_sequence_append_with_child_copy(table, (sources[0], replace(sources[1], writable=True)))
    with pytest.raises(ValueError, match="explicit positional child-pool writer"):
        lower_sequence_append(table)
    remap = {value_id: value_id + 100 for value_id in sequence_member_roles(table)}
    mapped = map_sequence_descriptor(table, remap, sequence_id=101, child_table_pool=None)
    assert mapped.heap_owner_value_id == 106
    assert sequence_member_roles(mapped)[141] == {
        (101, ("positional_child_pool", 1, "length_value_id"))
    }
    del remap[41]
    with pytest.raises(KeyError):
        map_sequence_descriptor(table, remap, sequence_id=101, child_table_pool=None)


@pytest.mark.parametrize("without_layout", [(), ("unknown",), ("ptr",)])
def test_positional_children_require_explicit_element_layouts(without_layout):
    table, sources = descriptors()
    # Without any payload column layout a zip-based copier has no work,
    # yet could otherwise publish the nonempty row's metadata and length.
    pools = tuple(replace(pool, column_dtypes=without_layout) for pool in table.child_pools)
    with pytest.raises(ValueError, match="explicit .*element layout"):
        replace(table, positional_child_pools=pools)
    with pytest.raises(ValueError, match="disjoint readonly"):
        lower_positional_sequence_append_with_child_copy(
            table, tuple(replace(source, column_dtypes=without_layout) for source in sources),
        )


@pytest.mark.parametrize("backend", ["c", "llvm"])
def test_atomic_positional_span_copy(backend, tmp_path):
    table, sources = descriptors()
    init = lower_sequence_allocate(table).entry
    append = lower_positional_sequence_append_with_child_copy(table, sources)
    assert append.complete
    owner = SSAValue(6, "ptr", shape=(1,), accounting={"heap_owner": True})
    release = Function("release", [owner], {"entry": BasicBlock(
        "entry", [heap_release(owner), Instr("Ret", [], None)]
    )})
    module = IRModule(functions={f.name: f for f in (init, *append.functions, release)})

    def build(function):
        if backend == "llvm":
            from src.compiler.ssa_llvm_backend import emit_ssa_function_to_llvm, compile_artifact
            artifact = emit_ssa_function_to_llvm(module, function.name)
            assert artifact.complete, artifact.shortfalls
            return compile_artifact(artifact, directory=tmp_path / function.name)
        from src.compiler.ssa_c_backend import emit_ssa_to_c
        artifact = emit_ssa_to_c(module, function.name)
        assert artifact.complete, artifact.shortfalls
        artifact.compile(tmp_path / function.name)
        return artifact

    artifacts = {function.name: build(function) for function in (init, append.entry, release)}

    def run(function, feeds):
        artifact = artifacts[function.name]
        if backend == "llvm":
            from src.compiler.ssa_llvm_backend import prepare_artifact_execution
            return prepare_artifact_execution(artifact, feeds).run()
        return artifact.prepare_execution(feeds).run()

    feeds = {i: np.zeros(1, dtype="uint64") for i in (6, 10, 11, 20, 21, 24, 25, 40, 41, 44, 45)}
    feeds.update({i: np.zeros(1, dtype="int64") for i in (2, 3, 22, 23, 26, 42, 43, 46, 61, 62, 71, 72)})
    status = dict(append.entry.metadata["named_outputs"])["status"]

    def arena(value_id, item_count, c_type=ctypes.c_int64):
        if item_count == 0:
            return []
        return list((c_type * item_count).from_address(int(feeds[value_id][0])))

    expected = []
    try:
        run(init, feeds)
        for left, right in (([], [4, 5]), ([7, 8, 9], []), ([7, 8, 9], []), ([2], list(range(17)))):
            for base, items in zip((60, 70), (left, right)):
                feeds[base] = np.array(items, dtype="int64")
                feeds[base + 1][0] = feeds[base + 2][0] = len(items)
            assert run(append.entry, feeds).buffers[status].item() == 1
            expected.append((left, right))
            feeds[60][:] = -1
            feeds[70][:] = -2
            row_count = int(feeds[2][0])
            assert row_count == len(expected)
            for pool in table.child_pools:
                ordinal = pool.handle_column
                stride = int(feeds[pool.row_stride_value_id][0])
                lengths = arena(pool.length_value_id, row_count)
                data = arena(pool.column_value_ids[0], int(feeds[pool.capacity_value_id][0]))
                assert arena(table.column_value_ids[ordinal], row_count) == list(range(row_count))
                assert lengths == [len(row[ordinal]) for row in expected]
                assert feeds[pool.shape_stride_value_id][0] == 1
                assert arena(pool.shape_value_id, row_count, ctypes.c_int32) == lengths
                assert arena(pool.rank_value_id, row_count, ctypes.c_int32) == [1] * row_count
                assert [data[i * stride:i * stride + length] for i, length in enumerate(lengths)] == [
                    row[ordinal] for row in expected
                ]
        before = {i: feeds[i].copy() for i in sequence_member_roles(table) if i in feeds}
        feeds[71][0] = feeds[72][0] + 1
        assert run(append.entry, feeds).buffers[status].item() == 2
        for value_id, saved in before.items():
            np.testing.assert_array_equal(feeds[value_id], saved)
    finally:
        run(release, {6: feeds[6]})
    assert feeds[6][0] == 0
