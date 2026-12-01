"""Birth of the two tuple-valued calls in octet_lz's unrolled table comprehension."""
import pytest

from src.common.tensors.compression.octet_lz import _int, _MODULI, _prefix_hashes, _tensor
from src.compiler import fortran_c_shell as shell
from src.compiler.concordance_declarations import CALLSITE_RETURN_MEMBER, SEQUENCE_STORAGE_LIFETIME, SequenceLifetimeKind
from src.compiler.identity_concordance import SHAPE_EDGE_PAGE, current_identity_book
from src.compiler.project_compilation_product import DEFAULT_PROJECT_EXTRACTION_CONTRACT
from src.compiler.precompile_to_ssa import _ControlSSABuilder
from src.transmogrifier.ssa import sequence_member_roles


SOURCE = """
def root(data: bytes):
    octets = _tensor(data)
    moduli = _MODULI
    tables = [_prefix_hashes(octets, modulus) for modulus in moduli]
    total = 0
    for (hashes, powers), modulus in zip(tables, moduli):
        total = total + _int(hashes[0]) + _int(powers[0]) + modulus
    return total
"""


def test_unrolled_hash_table_birth_uses_each_calls_two_projections(monkeypatch):
    class VerifiedBirth(Exception):
        pass

    original = shell._list_literal_mutations
    original_descriptor = _ControlSSABuilder._sequence_descriptor
    original_emit = _ControlSSABuilder.emit
    births = {}
    resident_descriptors = {}

    def inspect_birth(graph, sequence_ids):
        mutations = original(graph, sequence_ids)
        if graph.graph.get("function_name") != "root":
            return mutations
        for node_id, data in graph.nodes(data=True):
            attrs = data.get("attributes") or {}
            rows = attrs.get("materialized_value_ids") or ()
            if (node_id not in sequence_ids or attrs.get("materialization_kind") != "unrolled_loop"
                    or len(rows) != 2):
                continue
            current = current_identity_book()
            scope = graph.graph["lexical_read_scope"]
            birth = [item for item in mutations if item.sequence_value_id == node_id]
            assert [item.operator for item in birth] == ["clear", "append", "append"]
            for ordinal, (item, call) in enumerate(zip(birth[1:], rows)):
                assert item.argument_kind == "row" and item.effect_node_id == call
                assert item.display_member == (node_id, ordinal)
                assert len(item.argument_value_ids) == 2
                for index, member in enumerate(item.argument_value_ids):
                    assert (call, "base") in graph.nodes[member]["parents"]
                    descriptor = current.page(CALLSITE_RETURN_MEMBER).latest((scope, call, index, member))
                    assert descriptor[1:4] == ("int64", 1, "dynamic")
            first, second = (item.argument_value_ids for item in birth[1:])
            assert set(first).isdisjoint(second)
            attributes = graph.nodes[rows[1]]["attributes"]
            for wrong in (first, second[:1], tuple(reversed(second))):
                with monkeypatch.context() as broken:
                    broken.setitem(attributes, "aggregate_leaf_value_ids", wrong)
                    with pytest.raises(ValueError, match="ordered return-member receipts"):
                        original(graph, sequence_ids)
            births[int(node_id)] = tuple(
                (item.effect_node_id, ordinal, value_id)
                for item in birth[1:]
                for ordinal, value_id in enumerate(item.argument_value_ids)
            )
        return mutations

    def inspect_descriptor(builder, value_id, *args, **kwargs):
        descriptor = original_descriptor(builder, value_id, *args, **kwargs)
        if builder.function_name.endswith("__root") and int(value_id) in births:
            assert descriptor.heap_owner_value_id is not None
            assert descriptor.capacity_policy.value == "dynamic"
            assert descriptor.column_dtypes == ("int64", "int64")
            assert tuple(pool.handle_column for pool in descriptor.child_pools) == (0, 1)
            for pool in descriptor.child_pools:
                assert pool.column_dtypes == ("int64",) and pool.shape_value_id is not None
                assert sequence_member_roles(descriptor)[pool.length_value_id] == {
                    (value_id, ("positional_child_pool", pool.handle_column, "length_value_id"))
                }
            _, sources = builder.positional_tensor_row_layouts[value_id]
            member_cells = tuple(cell for cell in sources if cell.page == CALLSITE_RETURN_MEMBER)
            assert tuple(cell.row[1:] for cell in member_cells) == births[value_id]
            projected = {
                ordinal: target for source, target, _induction, ordinal
                in builder.program.projected_iterable_bindings if source == value_id
            }
            assert set(projected) == {0, 1}
            for member in member_cells:
                _, call_id, ordinal, leaf = member.row
                edge = builder._book().latest_ref(SHAPE_EDGE_PAGE, (
                    builder.shape_scope, projected[ordinal], member.row[0],
                    ("callsite_return_member", call_id, ordinal, leaf),
                    "projected_iterable_type", "projected_iterable_member", f"column:{ordinal}",
                ))
                assert edge is not None
                assert member in {cell for cell, _stage in builder._book().edges_into(edge)}
            lifetime = builder._book().page(SEQUENCE_STORAGE_LIFETIME).latest(
                (builder._scope(), int(value_id))
            )
            assert lifetime.kind is SequenceLifetimeKind.LOCAL_NEW
            assert lifetime.owner_cell.row[-1] == descriptor.heap_owner_value_id
            resident_descriptors[int(value_id)] = descriptor
        return descriptor

    def inspect_emit(builder, op, args, result=None, *, attributes=None):
        original_emit(builder, op, args, result, attributes=attributes)
        if not attributes or attributes.get("ssa_sequence_operation") != "allocate":
            return
        destination = resident_descriptors.get(attributes.get("sequence_id"))
        if destination is None:
            return
        assert builder.function_name.endswith("__root")
        assert result is None
        assert tuple(value.id for value in args) == tuple(
            value.id for value in builder.sequence_storage_values[destination.sequence_id]
        )
        helper = builder.sequence_helper_functions[attributes["callee"]]
        writes = tuple(instruction for block in helper.blocks.values()
                       for instruction in block.instrs if instruction.op == "Store")
        for pool in destination.child_pools:
            assert any(instruction.args[1].id == pool.shape_stride_value_id for instruction in writes)
        raise VerifiedBirth

    monkeypatch.setattr(shell, "_list_literal_mutations", inspect_birth)
    monkeypatch.setattr(_ControlSSABuilder, "_sequence_descriptor", inspect_descriptor)
    monkeypatch.setattr(_ControlSSABuilder, "emit", inspect_emit)
    with pytest.raises(VerifiedBirth):
        shell.lower_ast_source_to_ssa(
            SOURCE, "root", name="unrolled_hash_table_birth",
            python_bindings={"_tensor": _tensor, "_int": _int, "_prefix_hashes": _prefix_hashes, "_MODULI": _MODULI},
            extraction_contract=DEFAULT_PROJECT_EXTRACTION_CONTRACT,
        )
