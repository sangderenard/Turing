from __future__ import annotations

import numpy as np

from src.common.tensors.abstraction import AbstractTensor
from src.common.tensors.numpy_backend import NumPyTensorOperations
from src.common.tensors.operator_catalog import (
    NON_OPERATOR_PUBLIC_API,
    OPERATOR_ALIASES,
    PUBLIC_ABSTRACT_TENSOR_OPERATOR_NAMES,
)
from src.transmogrifier.operator_defs import (
    abstract_tensor_funcs,
    abstract_tensor_sigs,
    operator_signatures,
)


def test_tensor_constructor_spelling_is_canonicalized_during_ast_ingestion():
    import ast

    from src.transmogrifier.graph.node_special_cases import tensor_operation_name

    for spelling in (
        "Tensor([1.0])",
        "torch.Tensor([1.0])",
        "np.asarray([1.0], dtype=float)",
        "numpy.asarray(value)",
    ):
        call = ast.parse(spelling, mode="eval").body
        assert tensor_operation_name(call) == "tensor"
        assert isinstance(call.func, ast.Name)
        assert call.func.id == "tensor"


def test_frontend_qualified_tensor_call_is_abstracted_during_ast_ingestion():
    import ast

    from src.transmogrifier.graph.node_special_cases import tensor_operation_name

    for spelling in (
        "torch.real(value)",
        "numpy.repeat(value, 2)",
        "np.linalg.solve(matrix, rhs)",
    ):
        call = ast.parse(spelling, mode="eval").body
        expected = call.func.attr
        assert tensor_operation_name(call) == expected
        # The concrete namespace is excluded from lexical resolution, while
        # the original call spelling remains available for candidate-only
        # tensor proof. Only Tensor(...) itself is rewritten to tensor(...).
        assert isinstance(call.func, ast.Attribute)
        assert call._abstract_tensor_frontend_reference == expected


def test_early_screening_recognizes_imported_frontend_aliases():
    import ast

    from src.compiler.ast_control_normalization import _filter_torch_device_placement

    tree = ast.parse("""
import numpy as arrays
import torch as tensors
import numpy as shadowed

def root(values, shadowed):
    left = arrays.asarray(values)
    right = tensors.Tensor(values)
    return shadowed.asarray(values)
""")
    _filter_torch_device_placement(tree)
    left, right, user_call = (statement.value for statement in tree.body[-1].body)
    for call in (left, right):
        assert isinstance(call.func, ast.Name)
        assert call.func.id == "tensor"
        assert call._abstract_tensor_frontend_reference == "tensor"
    assert isinstance(user_call.func, ast.Attribute)
    assert not hasattr(user_call, "_abstract_tensor_frontend_reference")


def test_numpy_ndarray_annotation_uses_the_abstract_tensor_parameter_abi():
    from types import SimpleNamespace

    from src.compiler.authored_parameter_abi import _authored_tensor_parameter_value_abi

    graph = SimpleNamespace(
        graph={"function_parameter_annotations": {
            "numpy_array": "numpy.ndarray",
            "import_alias": "arrays.ndarray",
            "conventional_alias": "np.ndarray",
            "torch_tensor": "torch.Tensor",
            "unrelated": "other.ndarray",
            "shadow": "shadowed.ndarray",
        }},
        python_bindings={"arrays": np, "shadowed": object()},
    )
    receipts = _authored_tensor_parameter_value_abi(graph)
    assert set(receipts) == {
        "numpy_array", "import_alias", "conventional_alias", "torch_tensor",
    }
    assert receipts["numpy_array"] == receipts["torch_tensor"] == {
        "python_type": "AbstractTensor",
        "storage": "span",
        "rank": 1,
        "mutable": False,
    }
    assert receipts["import_alias"] == receipts["numpy_array"]
    assert receipts["conventional_alias"] == receipts["numpy_array"]


def test_public_abstract_tensor_api_is_explicitly_classified():
    public = {
        name for name in dir(AbstractTensor)
        if not name.startswith("_")
    }

    assert not (
        public
        - PUBLIC_ABSTRACT_TENSOR_OPERATOR_NAMES
        - NON_OPERATOR_PUBLIC_API
    )


def test_every_catalogued_operator_has_a_handler_and_schema():
    expected = PUBLIC_ABSTRACT_TENSOR_OPERATOR_NAMES

    assert expected <= abstract_tensor_funcs.keys()
    assert expected <= abstract_tensor_sigs.keys()
    assert expected <= operator_signatures.keys()
    assert all(callable(abstract_tensor_funcs[name]) for name in expected)


def test_compatibility_spellings_share_the_canonical_handler():
    for alias, canonical in OPERATOR_ALIASES.items():
        assert abstract_tensor_funcs[alias] is abstract_tensor_funcs[canonical]
        assert abstract_tensor_sigs[alias] is abstract_tensor_sigs[canonical]


def test_newly_catalogued_handlers_execute_through_abstract_tensor():
    value = NumPyTensorOperations.tensor(
        np.arange(6, dtype=np.float32).reshape(2, 3)
    )

    reshaped = abstract_tensor_funcs["reshape"](value, 3, 2)
    clamped = abstract_tensor_funcs["clamp"](value, 1.0, 4.0)
    transposed = abstract_tensor_funcs["T"](value)

    np.testing.assert_array_equal(
        np.asarray(reshaped.tolist()),
        np.arange(6, dtype=np.float32).reshape(3, 2),
    )
    np.testing.assert_array_equal(
        np.asarray(clamped.tolist()),
        np.asarray([[1, 1, 2], [3, 4, 4]], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(transposed.tolist()),
        np.arange(6, dtype=np.float32).reshape(2, 3).T,
    )
