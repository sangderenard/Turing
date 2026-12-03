"""Projected tuple member classes must be proved by every live materialized call."""

from pathlib import Path

import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.common.tensors.compression.octet_lz import _int, _MODULI, _prefix_hashes, _tensor
from src.common.tensors.topological_reducer import _source_numeric_scope
from src.compiler import resident_sequence_materialization as materialization
from src.compiler import source_owned_child_read_phase as read_phase
from src.compiler.concordance_declarations import (
    CONTROL_PROGRAM, PLANNER_SPECIALIZATION_PAGE, PROCESS_GRAPH_OPERANDS,
    RETURN_SITE_SLOT, SOURCE_LITERAL_VALUE, SOURCE_VALUE_CLASS, VALUE_TYPE_ABI,
)
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa


SOURCE = """
def root(octets: AbstractTensor, positions: AbstractTensor, safe: AbstractTensor, source: AbstractTensor):
    tables = [_prefix_hashes(octets, modulus) for modulus in _MODULI]
    total = 0
    for (hashes, powers), modulus in zip(tables, _MODULI):
        here = (hashes[positions + safe] - hashes[positions] * powers[safe]) % modulus
        there = (hashes[source + safe] - hashes[source] * powers[safe]) % modulus
        total = total + _int(((here - there) == 0).to_dtype("int64").sum())
    return total
"""


@pytest.mark.parametrize("moduli, scalar_proved", [
    (_MODULI, True), ((2147483647, True), False),
    ((2147483647, 1 << 63), False),
])
def test_positional_classes_follow_exact_call_forks_and_return_ordinals(
    monkeypatch, moduli, scalar_proved,
):
    tensor = "src.common.tensors.abstraction.AbstractTensor"
    probe = materialization.positional_tensor_return_member_class_sources
    pristine_phase = read_phase._read_phase
    proofs = {}

    def check_member(book, caller, site, member, ordinal, callee):
        arguments = book, caller, site, member, ordinal, callee
        proof = probe(*arguments)
        assert proof
        leaf_class, = (cell for cell in proof if cell.page == SOURCE_VALUE_CLASS)
        slot, = (cell for cell in proof if cell.page == RETURN_SITE_SLOT)
        assert leaf_class.row == (_source_numeric_scope(callee), int(leaf_class.row[1]))
        assert slot.row[2] == ordinal
        assert probe(book, caller, site, member, 1 - ordinal, callee) == ()
        for (other_site, other_ordinal), other in proofs.items():
            if other_site != site:
                assert probe(book, caller, site, member, ordinal, other[-1]) == ()
                foreign_proof = probe(*other)
                foreign_literal, = (
                    cell for cell in foreign_proof if cell.page == PLANNER_SPECIALIZATION_PAGE
                )
                scope = caller.G.graph["lexical_read_scope"]
                arguments_ref = book.latest_ref(PROCESS_GRAPH_OPERANDS, (scope, site))
                actual, = (
                    source for source, role in book.page(PROCESS_GRAPH_OPERANDS).cell(
                        arguments_ref.row, arguments_ref.column,
                    ) if role == "arg:1"
                )
                original_edges = type(book).edges_into

                def shared_literal(self, ref):
                    edges = tuple(original_edges(self, ref))
                    if self is book and ref == foreign_literal:
                        return (*edges, (actual, edges[0][1]))
                    return edges

                with monkeypatch.context() as damage:
                    damage.setattr(type(book), "edges_into", shared_literal)
                    assert probe(book, caller, site, member, ordinal, other[-1]) == ()
            elif other_ordinal != ordinal:
                assert probe(book, caller, site, other[3], ordinal, callee) == ()

        latest_ref = type(book).latest_ref
        def missing(self, page, row, *args, **kwargs):
            if self is book and (page, row) == (leaf_class.page, leaf_class.row):
                return None
            return latest_ref(self, page, row, *args, **kwargs)

        with monkeypatch.context() as damage:
            damage.setattr(type(book), "latest_ref", missing)
            assert probe(*arguments) == ()

        edges_into = type(book).edges_into
        def stale_class(self, ref):
            if self is book and ref == leaf_class:
                return ()
            return edges_into(self, ref)

        with monkeypatch.context() as damage:
            damage.setattr(type(book), "edges_into", stale_class)
            assert probe(*arguments) == ()
        # An independently authored second site cannot disappear merely because
        # the current container/slot ledger is a surviving unanimous subset.
        sites = callee.graph["return_site_spans"]
        with monkeypatch.context() as damage:
            damage.setitem(callee.graph, "return_site_spans", {
                **sites, leaf_class: next(iter(sites.values())),
            })
            assert probe(*arguments) == ()
        proofs[site, ordinal] = arguments
        return proof

    checked_targets = []

    class ReadPhaseObserved(Exception):
        pass

    def check_phase(book, scope, sequence, loop, target, all_targets):
        assert len(proofs) == 4
        assert len({entry[-1].graph["lexical_read_scope"] for entry in proofs.values()}) == 2
        assert set(all_targets) == {0, 5}
        # Node 2 is the `modulus` target of `for modulus in _MODULI`.
        modulus_abi = book.latest_ref(VALUE_TYPE_ABI, (scope, 2))
        if not scalar_proved:
            assert modulus_abi is None
        else:
            assert modulus_abi is not None
            modulus_arm, = book.page(VALUE_TYPE_ABI).cell(
                modulus_abi.row, modulus_abi.column,
            ).physical_alternatives
            assert (modulus_arm.identity, modulus_arm.storage,
                    modulus_arm.dtype, modulus_arm.rank,
                    modulus_arm.metadata_state) == (
                "builtins.int", "scalar", "int64", 0, "static",
            )
            modulus_causes = {source for source, _ in book.edges_into(modulus_abi)}
            modulus_class, = (
                source for source in modulus_causes
                if source.page == SOURCE_VALUE_CLASS and source.row[1] == 2
            )
            assert book.page(SOURCE_VALUE_CLASS).cell(
                modulus_class.row, modulus_class.column,
            )[0] == "builtins.int"
            assert any(source.page == CONTROL_PROGRAM for source in modulus_causes)
            assert any(
                source.page == SOURCE_LITERAL_VALUE
                and book.page(SOURCE_LITERAL_VALUE).cell(
                    source.row, source.column,
                ) == (2147483647, 2147483629)
                for source in modulus_causes
            )
        for ordinal, value in enumerate(all_targets):
            ref = book.latest_ref(VALUE_TYPE_ABI, (scope, value))
            arm, = book.page(VALUE_TYPE_ABI).cell(ref.row, ref.column).physical_alternatives
            assert (arm.identity, arm.storage, arm.dtype, arm.rank, arm.metadata_state) == (
                tensor, "span", "int64", 1, "dynamic",
            )
            class_ref, = (
                source for source, _ in book.edges_into(ref)
                if source.page == SOURCE_VALUE_CLASS and source.row[1] == value
            )
            assert class_ref == book.latest_ref(SOURCE_VALUE_CLASS, class_ref.row)
            causes = {source for source, _ in book.edges_into(class_ref)}
            leaf_classes = {cell for cell in causes if cell.page == SOURCE_VALUE_CLASS}
            assert leaf_classes == {
                cell for (site, column), arguments in proofs.items() if column == ordinal
                for cell in probe(*arguments) if cell.page == SOURCE_VALUE_CLASS
            }
        for node in (13, 14, 15, 20, 21, 22):
            ref = book.latest_ref(VALUE_TYPE_ABI, (scope, node))
            assert ref is not None, node
            arm, = book.page(VALUE_TYPE_ABI).cell(ref.row, ref.column).physical_alternatives
            assert (arm.identity, arm.storage, arm.dtype, arm.rank, arm.metadata_state) == (
                tensor, "span", "int64", 1, "dynamic",
            )
            operands = book.page(PROCESS_GRAPH_OPERANDS).latest((scope, node))
            selector, = (source for source, role in operands if role == "index")
            selector_ref = book.latest_ref(VALUE_TYPE_ABI, selector.row)
            assert selector_ref is not None, (node, selector.row)
            selector_arm, = book.page(VALUE_TYPE_ABI).cell(
                selector_ref.row, selector_ref.column,
            ).physical_alternatives
            assert (selector_arm.identity, selector_arm.storage, selector_arm.dtype,
                    selector_arm.rank, selector_arm.metadata_state) == (
                tensor, "span", "int64", 1, "dynamic",
            )
        arguments = (book, scope, sequence, loop, target, all_targets)
        proof = pristine_phase(*arguments)
        assert proof
        original_edges = type(book).edges_into
        for node, base_node in ((13, 0), (15, 5)):
            output = book.latest_ref(VALUE_TYPE_ABI, (scope, node))
            base = book.latest_ref(VALUE_TYPE_ABI, (scope, base_node))
            operands = book.page(PROCESS_GRAPH_OPERANDS).latest((scope, node))
            selector, = (source for source, role in operands if role == "index")
            selector_abi = book.latest_ref(VALUE_TYPE_ABI, selector.row)
            assert {base, selector_abi} <= {
                source for source, _ in book.edges_into(output)
            }
            for removed in (base, selector_abi):
                def damaged_edges(self, ref):
                    edges = original_edges(self, ref)
                    if self is book and ref == output:
                        return tuple(
                            (source, stage) for source, stage in edges
                            if source != removed
                        )
                    return edges
                with monkeypatch.context() as damage:
                    damage.setattr(type(book), "edges_into", damaged_edges)
                    assert pristine_phase(*arguments) is None
        checked_targets.append(target)
        raise ReadPhaseObserved

    full_inventory = materialization.complete_positional_tensor_row_producers
    checked_inventory = []

    def check_inventory(graph, source, mutations):
        rows = full_inventory(graph, source, mutations)
        assert len(rows) == 2
        last, _ = rows[-1]
        remaining = tuple(write for write in mutations if not (
            write.sequence_value_id == source and write.operator == "append"
            and write.effect_node_id == last
        ))
        assert full_inventory(graph, source, remaining) == ()
        checked_inventory.append(source)
        return rows

    monkeypatch.setattr(materialization, "complete_positional_tensor_row_producers", check_inventory)
    monkeypatch.setattr(materialization, "positional_tensor_return_member_class_sources", check_member)
    monkeypatch.setattr(read_phase, "_read_phase", check_phase)
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [
            {"function": "root", "parameter": name, "storage": "span",
             "rank": 1, "dtype": "int64", "python_type": tensor}
            for name in ("octets", "positions", "safe", "source")
        ],
        "records": {}, "bindings": [],
    })
    with pytest.raises(ReadPhaseObserved):
        lower_ast_source_to_ssa(
            SOURCE, "root", name="positional_return_leaf_class",
            python_bindings={
                **{name: globals()[name] for name in (
                    "AbstractTensor", "_int", "_prefix_hashes", "_tensor",
                )},
                "_MODULI": moduli,
            },
            extraction_contract=contract,
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=lambda _: None, progress_bars=False,
        )
    assert checked_targets
    assert checked_inventory
