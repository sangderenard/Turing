"""A tensor_region boundary result needs a stated element dtype (case 9b4f2402).

Ticket e0682ba2, W6: a pickle.load lowered to ``__turing_tensor_payload_load``
declares ``result_dtype tensor_region``.  Without a stated element dtype the
boundary is refused while lowering, naming the callsite, instead of reaching
emit and failing in dtype_layout with "no dtype layout declared".
"""

import ast
from pathlib import Path

import pytest

from src.compiler.fortran_c_shell import (
    _installable_native_boundary,
    _unstated_tensor_region_result,
    lower_ast_source_to_ssa,
)
from src.compiler.precompile_to_ssa import SSALoweringIncompleteError
from src.transmogrifier.graph.python_special_cases import _tensor_payload_receipt

ROOT = Path(__file__).resolve().parents[1]


def _boundary(parameters):
    call = ast.parse("f(x)", mode="eval").body
    return {"expr_obj": call, "extraction_contract": {
        "action": "use_native", "parameters": parameters,
    }}


def test_the_payload_load_receipt_states_no_element_dtype_and_is_refused():
    parameters = _tensor_payload_receipt("load")["parameters"]
    reason = _unstated_tensor_region_result(parameters)
    assert reason is not None and "result_element_dtype" in reason
    assert not _installable_native_boundary(_boundary(parameters))


def test_a_stated_element_dtype_or_another_result_is_installable():
    stated = dict(_tensor_payload_receipt("load")["parameters"], result_element_dtype="float32")
    assert _unstated_tensor_region_result(stated) is None
    assert _installable_native_boundary(_boundary(stated))
    save = _tensor_payload_receipt("save")["parameters"]
    assert _unstated_tensor_region_result(save) is None
    assert _installable_native_boundary(_boundary(save))


def test_a_loaded_tensor_returned_from_root_is_a_named_lowering_refusal():
    source = (
        "import pickle\n"
        "def _load(path):\n"
        "    with open(path, 'rb') as handle:\n"
        "        return pickle.load(handle)\n"
        "def root():\n"
        "    return _load('x.bin')\n"
    )
    with pytest.raises(SSALoweringIncompleteError) as refused:
        lower_ast_source_to_ssa(
            source, "root", name="tensor_region_w6",
            extraction_contract=str(ROOT / "extraction_contracts" / "program_extraction.yaml"),
            progress_bars=False,
        )
    message = str(refused.value)
    assert "external-reference-result" in message
    assert "tensor_region result has no stated element dtype" in message
    assert "no dtype layout declared" not in message
