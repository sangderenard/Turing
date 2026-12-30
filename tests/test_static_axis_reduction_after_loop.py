"""An axis reduction whose result is static keeps static storage, also after a loop.

holodeck_contact_row (2026-12-30) carries a 25x1 tensor through a loop and then takes ``rests.max(dim=0, keepdim=True)``.
The planner proves the result 1x1, and the lowering still gave it an owned heap carrier, which only a runtime extent has:
"an owned heap tensor requires dynamic extent metadata".
"""

from pathlib import Path

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import (
    c_backend_repository_ssa_reference,
)
from src.compiler.concordance_declarations import TENSOR_REDUCTION_DOMAIN
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.identity_concordance import identity_book

SOURCE = """
def root(seeds, matrix, tilt):
    dx = seeds[:, 0:1]
    dz = seeds[:, 1:2]
    rests = dx * 0.0 - 1e9
    gx = dx * 0.0
    step_x = dx * 0.0
    for turn in range(9):
        tx = dx + step_x
        there = (tx @ matrix).sum(dim=1, keepdim=True) + dz
        up = ((there - rests) * 1e15).clamp(min=0.0, max=1.0)
        stay = 1.0 - up
        dx = up * tx + stay * dx
        rests = up * there + stay * rests
        gx = up * tx + stay * gx
        step_x = up * 0.1 * tx + stay * 0.5 * step_x
    best = rests.max(dim=0, keepdim=True)
    chosen = ((rests - best) * 1e12 + 1.0).clamp(min=0.0, max=1.0)
    share = chosen / chosen.sum(dim=0, keepdim=True)
    return (share * gx).sum(dim=0, keepdim=True), best  + tilt
"""


def test_static_axis_reduction_after_a_loop_owns_no_heap():
    contract = ExtractionContract(
        Path(__file__).resolve().parents[1]
        / "extraction_contracts/program_extraction.yaml"
    ).with_program_abi({
        "values": [{
            "function": "root", "parameter": name, "storage": "span",
            "dtype": "float64", "rank": 2, "shape": shape,
            "python_type": "src.common.tensors.abstraction.AbstractTensor",
        } for name, shape in (("seeds", [25, 2]), ("matrix", [1, 4]), ("tilt", [1, 1]))],
        "records": {}, "bindings": [],
    })
    module, _, _ = lower_ast_source_to_ssa(
        SOURCE, "root", name="static_axis_reduction_after_loop",
        python_bindings={"AbstractTensor": AbstractTensor},
        extraction_contract=contract,
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress=lambda _: None, progress_bars=False,
    )
    page = identity_book(module).page(TENSOR_REDUCTION_DOMAIN)
    found = 0
    for scope, result in page.rows():
        descriptor = module.tensor_tables.get(scope)
        descriptor = descriptor and descriptor.by_id(result)
        if descriptor is not None and descriptor.shape == (1, 1):
            assert descriptor.metadata_state == "static"
            assert descriptor.heap_owner_value_id is None
            found += 1
    assert found
