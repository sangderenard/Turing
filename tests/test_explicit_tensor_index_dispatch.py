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
