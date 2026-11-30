"""Contracted factories keep their exact authored occurrence and return port."""

from dataclasses import replace
from pathlib import Path
from types import FunctionType

import pytest

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.common.tensors.compression.octet_lz import _tensor
from src.compiler import native_tensor_family
from src.compiler.concordance_declarations import (
    NATIVE_TENSOR_FAMILY_SOURCE, READ_SCOPE_FORK, RETURN_SITE_SLOT,
    SOURCE_CALLABLE_SIGNATURE, STATIC_REFERENCE_USE, STATIC_SYMBOL_DEFINITION,
)
from src.compiler.extraction_contract import ExtractionContract, ExtractionContractError
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa


def test_dispatch_only_contract_survives_without_any_physical_argument_abi():
    declaration = {
        "function": "root",
        "factory": "src.common.tensors.compression.octet_lz._tensor",
        "backend": "src.common.tensors.numpy_backend.NumPyTensorOperations",
        "getitem": "src.common.tensors.abstraction.AbstractTensor.__getitem__",
        "result": "owned_rank_one_int64_tensor",
    }
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [], "tensor_index_dispatch": [declaration],
    })
    seen = []

    def capture(graph):
        entry = graph.function_table.entry("root")
        seen.extend((graph.G.graph.get("program_abi"), entry.graph.G.graph.get("program_abi")))

    with AbstractTensor.use_backend("numpy"), pytest.raises(
        ExtractionContractError, match="NumPy factory lineage absent at call",
    ):
        lower_ast_source_to_ssa(
            "def root(x: int) -> int:\n    return int(_tensor([x]).sum().item())\n",
            "root", python_bindings={"_tensor": _tensor},
            extraction_contract=contract, resolved_process_graph_sink=capture,
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=lambda _: None, progress_bars=False,
        )

    assert seen == [contract.program_abi.receipt()] * 2


def test_contracted_factory_calls_bind_distinct_results_and_current_source(monkeypatch):
    class CheckedAllCalls(Exception):
        pass

    source = """
def root(a: bytes, b: bytes, c: bytes, d: bytes):
    one = _tensor(a)
    two = _tensor(b)
    three = _tensor(c)
    four = _tensor(d)
    return (one.sum() + two.sum() + three.sum() + four.sum()).item()
"""
    declaration = {
        "function": "root",
        "factory": "src.common.tensors.compression.octet_lz._tensor",
        "backend": "src.common.tensors.numpy_backend.NumPyTensorOperations",
        "getitem": "src.common.tensors.abstraction.AbstractTensor.__getitem__",
        "result": "owned_rank_one_int64_tensor",
    }
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": name, "storage": "span",
             "rank": 1, "dtype": "int64", "python_type": "builtins.bytes"}
            for name in ("a", "b", "c", "d")
        ], "tensor_index_dispatch": [declaration],
    })
    reader = native_tensor_family.numpy_factory_call_lineage
    seen = {}

    def check(book, caller, plan, child, source_definition):
        proof = reader(book, caller, plan, child, source_definition)
        assert proof
        site = int(plan.callsite_id)
        use, = (cell for cell in proof if cell.page == STATIC_REFERENCE_USE)
        assert len({cell.row[0] for cell in proof if cell.page == RETURN_SITE_SLOT}) == 2
        returned, caller_result = plan.result_bindings[0]
        assert caller_result == site
        if seen:
            other = next(iter(seen))
            assert not reader(
                book, caller, replace(plan, result_bindings=((returned, other),)),
                child, source_definition,
            )

        original = type(book).edges_into

        def missing_definition(self, ref):
            edges = original(self, ref)
            if self is book and ref == use:
                return tuple(edge for edge in edges if edge[0] != source_definition)
            return edges

        with monkeypatch.context() as damage:
            damage.setattr(type(book), "edges_into", missing_definition)
            assert not reader(book, caller, plan, child, source_definition)
        latest = type(book).latest_ref
        for page in (SOURCE_CALLABLE_SIGNATURE, STATIC_SYMBOL_DEFINITION):
            stale, = (cell for cell in proof if cell.page == page)

            def missing_current(self, declaration, row):
                if self is book and declaration == stale.page and row == stale.row:
                    return None
                return latest(self, declaration, row)

            with monkeypatch.context() as damage:
                damage.setattr(type(book), "latest_ref", missing_current)
                assert not reader(book, caller, plan, child, source_definition)

        def incomplete_child_scope(self, ref):
            edges = original(self, ref)
            if self is book and ref.page == RETURN_SITE_SLOT and ref.row[0] == child.graph["lexical_read_scope"]:
                return tuple(edge for edge in edges if edge[1] != READ_SCOPE_FORK)
            return edges

        with monkeypatch.context() as damage:
            damage.setattr(type(book), "edges_into", incomplete_child_scope)
            assert not reader(book, caller, plan, child, source_definition)

        if not seen:
            impostor = FunctionType(_tensor.__code__, _tensor.__globals__, _tensor.__name__)
            assert impostor.__qualname__ == _tensor.__qualname__
            assert not native_tensor_family.numpy_factory_definition_sources(impostor, book=book)
            require = native_tensor_family.require_numpy_factory_calls
            with pytest.raises(ExtractionContractError, match="factory activation absent"):
                require(book, caller, (), {}, programme_dispatch=(declaration,))
            family_page = book.page(NATIVE_TENSOR_FAMILY_SOURCE)
            rows = type(family_page).rows

            def conflicting_inventory(self):
                existing = tuple(rows(self))
                if self is family_page:
                    return (*existing, ("another-definition:root", "__getitem__", 0))
                return existing

            with monkeypatch.context() as damage:
                damage.setattr(type(family_page), "rows", conflicting_inventory)
                with pytest.raises(ExtractionContractError, match="expected one current"):
                    require(book, caller, (plan,), {site: child}, programme_dispatch=(declaration,))

        seen[site] = plan.argument_bindings
        if len(seen) == 4:
            raise CheckedAllCalls
        return proof

    monkeypatch.setattr(native_tensor_family, "numpy_factory_call_lineage", check)
    with AbstractTensor.use_backend("numpy"), pytest.raises(CheckedAllCalls):
        lower_ast_source_to_ssa(
            source, "root", python_bindings={"_tensor": _tensor},
            extraction_contract=contract,
            tensor_ssa_reference=c_backend_repository_ssa_reference(),
            progress=lambda _: None, progress_bars=False,
        )
    assert len(set(seen.values())) == 4
