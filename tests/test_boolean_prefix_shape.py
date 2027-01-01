"""A Boolean prefix selects a runtime number of intact tensor rows."""

from pathlib import Path

import pytest

from src.common.tensors import AbstractTensor
from src.compiler.concordance_declarations import VALUE_TYPE_ABI
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import (
    SHAPE_STATE_PAGE, IdentityBook, concordant_shape_transformation_state,
)


def test_masked_vertex_abi_cites_the_selected_rows(monkeypatch):
    class ObservedSelection(Exception):
        pass

    original = IdentityBook.post

    def inspect(book, page, row, fact, **kwargs):
        cell = original(book, page, row, fact, **kwargs)
        if page == VALUE_TYPE_ABI:
            for arm in fact.physical_alternatives:
                if arm.dtype == "float64" and arm.metadata_state == "dynamic":
                    assert arm.shape == ()
                    assert (arm.rank, arm.row_shape) == (2, (3,))
                    shape_cell, = (ref for ref in arm.source_cells
                                   if ref.page == SHAPE_STATE_PAGE and ref.row[-1] == row[-1])
                    assert book.latest_ref(SHAPE_STATE_PAGE, shape_cell.row) == shape_cell
                    assert concordant_shape_transformation_state(
                        *shape_cell.row, book=book,
                    ) == ((), "float64", 2, "dynamic", (3,))
                    raise ObservedSelection
        return cell

    monkeypatch.setattr(IdentityBook, "post", inspect)
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1] / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "records": {}, "bindings": [], "values": [
            {"function": "root", "parameter": name, "storage": "span",
             "dtype": dtype, "rank": len(shape), "shape": shape,
             "python_type": "src.common.tensors.abstraction.AbstractTensor"}
            for name, dtype, shape in (("points", "float64", [4, 3]), ("mask", "bool", [4]))
        ],
    })
    with pytest.raises(ObservedSelection):
        lower_ast_source_to_ssa(
            """
def root(points: AbstractTensor, mask: AbstractTensor):
    selected = points[mask]
    return selected.mean(axis=0)
""", "root", name="boolean_prefix_abi", extraction_contract=contract,
            python_bindings={"AbstractTensor": AbstractTensor},
            progress=lambda _: None, progress_bars=False,
        )
