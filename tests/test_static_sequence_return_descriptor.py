import ast

import pytest

from src.common.tensors.compression import octet_lz
from src.compiler import glsl_deployment_strategy as deployment
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.project_compilation_product import DEFAULT_PROJECT_EXTRACTION_CONTRACT


def test_real_tensor_return_is_specialized_on_a_literal_list(monkeypatch):
    source = "def root():\n    return _int(_tensor([0])[0])\n"
    descriptors = []
    original = deployment._tensor_descriptor

    def observe(graph, value_id, *args, **kwargs):
        descriptor = original(graph, value_id, *args, **kwargs)
        node = graph.G.nodes.get(value_id, {})
        expression = node.get("expr_obj")
        if (
            graph.G.graph.get("function_name") == "root"
            and isinstance(expression, ast.Call)
            and isinstance(expression.func, ast.Name)
            and expression.func.id == "_tensor"
            and descriptor is not None
        ):
            descriptors.append(descriptor)
        return descriptor

    class ReachedHierarchy(Exception):
        pass

    def stop_after_specialization(*_args, **_kwargs):
        raise ReachedHierarchy

    monkeypatch.setattr(deployment, "_tensor_descriptor", observe)
    monkeypatch.setattr(deployment, "_build_shell_hierarchy_plan", stop_after_specialization)
    with pytest.raises(ReachedHierarchy):
        lower_ast_source_to_ssa(
            source, "root", name="static_sequence_return",
            python_bindings={"_tensor": octet_lz._tensor, "_int": octet_lz._int},
            extraction_contract=DEFAULT_PROJECT_EXTRACTION_CONTRACT,
        )
    assert descriptors
    assert {(item["rank"], item["dtype"]) for item in descriptors} == {(1, "int64")}
