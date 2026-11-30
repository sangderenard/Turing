from pathlib import Path

import pytest

from src.common.tensors.abstraction import AbstractTensor, BACKEND_REGISTRY
from src.common.tensors import numpy_backend
from src.common.tensors.numpy_backend import NumPyTensorOperations
from src.compiler.concordance_declarations import NATIVE_TENSOR_FAMILY_SOURCE
from src.compiler.extraction_contract import ExtractionContract, ExtractionContractError
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import current_identity_book
from src.compiler.native_tensor_family import selected_numpy_vector_index_source


DECLARATION = {
    "function": "root",
    "factory": "src.common.tensors.compression.octet_lz._tensor",
    "backend": "src.common.tensors.numpy_backend.NumPyTensorOperations",
    "getitem": "src.common.tensors.abstraction.AbstractTensor.__getitem__",
    "result": "owned_rank_one_int64_tensor",
}


def policy(entries):
    return ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [], "tensor_index_dispatch": entries,
    })


def test_explicit_vector_source_witness_is_fingerprinted():
    contract = policy([DECLARATION])
    assert contract.fingerprint != policy([]).fingerprint
    assert contract.fingerprint == policy([dict(reversed(tuple(DECLARATION.items())))]).fingerprint
    assert contract.program_abi.receipt()["tensor_index_dispatch"] == [DECLARATION]
    with pytest.raises(ExtractionContractError, match="duplicate source function"):
        policy([DECLARATION, DECLARATION])
    with pytest.raises(ExtractionContractError, match="unsupported source tensor index dispatch"):
        policy([{**DECLARATION, "backend": "torch"}])

    with AbstractTensor.use_backend("numpy"):
        book = current_identity_book()
        witness = selected_numpy_vector_index_source(
            contract.program_abi.tensor_index_dispatch[0], contract.fingerprint, book=book,
        )
    assert witness.page == NATIVE_TENSOR_FAMILY_SOURCE
    fact = book.page(witness.page).cell(witness.row, witness.column)
    assert dict(fact[0]) == DECLARATION


@pytest.mark.parametrize("mutation", ["registry", "named_registry", "hook", "code", "property", "lookup"])
def test_explicit_vector_source_rejects_changed_backend_at_compiler_entry(monkeypatch, mutation):
    class Replacement(NumPyTensorOperations):
        pass

    def replaced_getitem(self, index):
        return None

    with AbstractTensor.use_backend("numpy"):
        if mutation == "registry":
            monkeypatch.setitem(BACKEND_REGISTRY, "numpy", Replacement)
        elif mutation == "named_registry":
            Replacement.__module__ = NumPyTensorOperations.__module__
            Replacement.__qualname__ = NumPyTensorOperations.__qualname__
            monkeypatch.setattr(numpy_backend, "NumPyTensorOperations", Replacement)
            monkeypatch.setitem(BACKEND_REGISTRY, "numpy", Replacement)
        elif mutation == "hook":
            monkeypatch.setattr(NumPyTensorOperations, "get_item_", replaced_getitem, raising=False)
        elif mutation == "property":
            monkeypatch.setattr(NumPyTensorOperations, "tensor_type", property(lambda self: int))
        elif mutation == "lookup":
            monkeypatch.setattr(NumPyTensorOperations, "__getattr__", replaced_getitem, raising=False)
        else:
            monkeypatch.setattr(AbstractTensor.__getitem__, "__code__", replaced_getitem.__code__)
        with pytest.raises(ExtractionContractError, match="no exact source backend"):
            lower_ast_source_to_ssa(
                "def root(x: int) -> int:\n    return x\n", "root",
                extraction_contract=policy([DECLARATION]),
                progress=lambda _: None, progress_bars=False,
            )


def test_prefix_forks_bind_powers_like_to_current_root_factory(monkeypatch):
    import ast
    import sys

    from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
        c_backend_repository_ssa_reference,
    )
    from src.common.tensors.compression.octet_lz import _int, _MODULI, _prefix_hashes, _tensor
    from src.common.tensors.topological_reducer import _source_numeric_scope
    from src.compiler import native_tensor_family as family
    from src.compiler.concordance_declarations import (
        CANONICAL_VALUE, PLANNER_SPECIALIZATION_PAGE, PROCESS_GRAPH_OPERANDS, SOURCE_VALUE_CLASS,
    )
    from src.compiler.hierarchical_plan import PlanCall
    from src.compiler.identity_concordance import Ref

    source = """
def root(octets_data: bytes, positions_data: bytes, safe_data: bytes, source_data: bytes):
    octets = _tensor(octets_data)
    positions = _tensor(positions_data)
    safe = _tensor(safe_data)
    source = _tensor(source_data)
    tables = [_prefix_hashes(octets, modulus) for modulus in _MODULI]
    total = 0
    for (hashes, powers), modulus in zip(tables, _MODULI):
        here = (hashes[positions + safe] - hashes[positions] * powers[safe]) % modulus
        there = (hashes[source + safe] - hashes[source] * powers[safe]) % modulus
        total = total + _int(((here - there) == 0).to_dtype("int64").sum())
    return total
"""
    contract = policy([DECLARATION])
    abi = contract.program_abi.receipt()
    abi["values"] = [
        {
            "function": "root", "parameter": name, "storage": "span", "rank": 1,
            "dtype": "int64", "python_type": "builtins.bytes",
        }
        for name in ("octets_data", "positions_data", "safe_data", "source_data")
    ]
    contract = contract.with_program_abi(abi)
    verify_factories = family.require_numpy_factory_calls

    class ProofObserved(Exception):
        pass

    def observe(book, caller, calls, children, **kwargs):
        verify_factories(book, caller, calls, children, **kwargs)
        if caller.G.graph.get("function_name") != "root":
            return
        frame = sys._getframe(1)
        assert "shell" in frame.f_locals, "factory observer requires the active shell"
        shell = frame.f_locals["shell"]
        selected = tuple(
            (plan, child)
            for plan in calls
            for child in (shell.callsite_function_shells.get(plan.callsite_id),)
            if child is not None and child.process_graph.G.graph.get("function_name") == "_prefix_hashes"
        )
        assert len(selected) == 2
        read = family.numpy_powers_like_sources
        formals = []
        for index, (plan, child) in enumerate(selected):
            proof = read(book, caller, plan, child, calls, children)
            assert len(proof) == 2
            formals.extend(formal for _, formal, _ in proof)
            assert not read(book, caller, plan, selected[1 - index][1], calls, children)
            assert not read(book, caller, plan, child, calls, {})
            scope = caller.G.graph["lexical_read_scope"]
            operands = book.page(PROCESS_GRAPH_OPERANDS).latest((scope, plan.callsite_id))
            octets, = (value for value, role in operands if role == "arg:0")
            class_cell = book.latest_ref(SOURCE_VALUE_CLASS, (_source_numeric_scope(caller.G), octets.row[1]))
            assert class_cell is not None
            incoming = type(book).edges_into

            for damage in ("octets-only", "stale-static-use"):
                def damaged(self, ref, *args, **kwargs):
                    edges = incoming(self, ref, *args, **kwargs)
                    if ref != class_cell:
                        return edges
                    if damage == "octets-only":
                        return tuple((source, stage) for source, stage in edges if source == octets)
                    return tuple(
                        (Ref(source.page, source.row, source.column + 1), stage)
                        if source.page.name == "static_reference_use" else (source, stage)
                        for source, stage in edges
                    )

                with monkeypatch.context() as scoped:
                    scoped.setattr(type(book), "edges_into", damaged)
                    assert not read(book, caller, plan, child, calls, children)
            prefix_scope = child.process_graph.G.graph["lexical_read_scope"]
            nested = tuple(
                (nested_plan, nested_shell.process_graph.G.graph["lexical_read_scope"])
                for nested_plan in plan.callee.items if isinstance(nested_plan, PlanCall)
                for nested_shell in (child.callsite_function_shells.get(nested_plan.callsite_id),)
                if nested_shell is not None
                and nested_shell.process_graph.G.graph.get("function_name") == "_powers"
            )
            assert len(nested) == 2
            first, sibling = (
                book.latest_ref(CANONICAL_VALUE, (prefix_scope, nested_plan.callsite_id))
                for nested_plan, _ in nested
            )
            literal, sibling_literal = (
                book.latest_ref(PLANNER_SPECIALIZATION_PAGE, (nested_scope, "modulus"))
                for _, nested_scope in nested
            )
            assert first is not None and sibling is not None and first != sibling
            assert literal is not None and sibling_literal is not None and literal != sibling_literal
            assert first in {source for source, _ in book.edges_into(literal)}
            assert sibling in {source for source, _ in book.edges_into(sibling_literal)}

            def crossed_nested_call(self, ref, *args, **kwargs):
                edges = incoming(self, ref, *args, **kwargs)
                if ref != literal:
                    return edges
                return tuple((sibling if source == first else source, stage) for source, stage in edges)

            with monkeypatch.context() as scoped:
                scoped.setattr(type(book), "edges_into", crossed_nested_call)
                assert not read(book, caller, plan, child, calls, children)

            read_multiply = family.numpy_powers_seed_multiply_sources
            multiplies = read_multiply(book, caller, plan, child, calls, children)
            assert {cell.row[0] for cell, _ in multiplies} == {formal.row[0] for _, formal, _ in proof}
            assert len(multiplies) == 2
            for method, substitute in (
                ("_apply_operator__", lambda self, operation, left, right: left),
                ("get_dtype", lambda self: bool),
                ("ensure_tensor", lambda self, value: self),
            ):
                with monkeypatch.context() as scoped:
                    scoped.setattr(NumPyTensorOperations, method, substitute)
                    assert not read_multiply(book, caller, plan, child, calls, children)
            for graph, formal, _ in proof:
                multiply, = (ref for ref, _ in multiplies if ref.row[0] == formal.row[0])
                operands = book.page(PROCESS_GRAPH_OPERANDS).latest(multiply.row)
                scalar, = (ref for ref, role in operands if role == "rhs")
                with monkeypatch.context() as scoped:
                    scoped.setitem(graph.G.nodes[scalar.row[1]], "expr_obj", ast.Constant(value=False))
                    assert not read_multiply(book, caller, plan, child, calls, children)

            read_add = family.numpy_powers_seed_add_sources
            additions = read_add(book, caller, plan, child, calls, children)
            assert len(additions) == 2
            assert {cell.row[0] for cell, _ in additions} == {cell.row[0] for cell, _ in multiplies}
            with monkeypatch.context() as scoped:
                scoped.setattr(NumPyTensorOperations, "__add__", lambda self, other: self)
                assert not read_add(book, caller, plan, child, calls, children)
                assert read_multiply(book, caller, plan, child, calls, children)
            with monkeypatch.context() as scoped:
                replacement = lambda self, other: self
                scoped.setattr(AbstractTensor, "__add__", replacement)
                assert NumPyTensorOperations.__add__ is replacement
                assert not read_add(book, caller, plan, child, calls, children)
                assert read_multiply(book, caller, plan, child, calls, children)
            for graph, formal, _ in proof:
                add, add_sources = next((ref, causes) for ref, causes in additions if ref.row[0] == formal.row[0])
                own_mul, sibling_mul = sorted(
                    (ref for ref, _ in multiplies), key=lambda ref: ref.row[0] != formal.row[0],
                )
                assert own_mul in add_sources
                operand_page = book.page(PROCESS_GRAPH_OPERANDS)
                (lhs, _), (one, _) = operand_page.latest(add.row)
                assert lhs == own_mul
                node = graph.G.nodes[add.row[1]]
                parent_roles = tuple(node["parents"])
                with monkeypatch.context() as scoped:
                    scoped.setitem(graph.G.nodes[one.row[1]], "expr_obj", ast.Constant(value=True))
                    assert not read_add(book, caller, plan, child, calls, children)
                with monkeypatch.context() as scoped:
                    scoped.setitem(node, "parents", [
                        (value, "rhs" if role == "lhs" else "lhs") for value, role in parent_roles
                    ])
                    assert not read_add(book, caller, plan, child, calls, children)
                read_cell = type(operand_page).cell

                def crossed_multiply(page, row, column, default=None):
                    value = read_cell(page, row, column, default)
                    if page is operand_page and row == add.row:
                        return ((sibling_mul, "lhs"), (one, "rhs"))
                    return value

                with monkeypatch.context() as scoped:
                    scoped.setattr(type(operand_page), "cell", crossed_multiply)
                    assert not read_add(book, caller, plan, child, calls, children)
        assert len(set(formals)) == 4
        raise ProofObserved

    monkeypatch.setattr(family, "require_numpy_factory_calls", observe)
    with AbstractTensor.use_backend("numpy"), pytest.raises(ProofObserved):
        lower_ast_source_to_ssa(
            source, "root", name="reduced_octet_actual_gather",
            python_bindings={
                "AbstractTensor": AbstractTensor, "_int": _int, "_MODULI": _MODULI,
                "_prefix_hashes": _prefix_hashes, "_tensor": _tensor,
            },
            extraction_contract=contract,
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=lambda _: None, progress_bars=False,
        )
