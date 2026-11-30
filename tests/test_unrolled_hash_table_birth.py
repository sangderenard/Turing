"""Birth of the two tuple-valued calls in octet_lz's unrolled table comprehension."""
import pytest

from src.common.tensors.compression.octet_lz import _int, _MODULI, _prefix_hashes, _tensor
from src.compiler import fortran_c_shell as shell
from src.compiler.concordance_declarations import CALLSITE_RETURN_MEMBER
from src.compiler.identity_concordance import current_identity_book
from src.compiler.project_compilation_product import DEFAULT_PROJECT_EXTRACTION_CONTRACT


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
            raise VerifiedBirth
        return mutations

    monkeypatch.setattr(shell, "_list_literal_mutations", inspect_birth)
    with pytest.raises(VerifiedBirth):
        shell.lower_ast_source_to_ssa(
            SOURCE, "root",
            python_bindings={"_tensor": _tensor, "_int": _int, "_prefix_hashes": _prefix_hashes, "_MODULI": _MODULI},
            extraction_contract=DEFAULT_PROJECT_EXTRACTION_CONTRACT,
        )
