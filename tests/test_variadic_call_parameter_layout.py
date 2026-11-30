"""An explicitly empty positional layout is an authored call contract."""

import ast
from types import SimpleNamespace

import pytest

from src.compiler.call_argument_binding import (
    _callsite_parameter_name,
    _method_parameter_layout,
    _variadic_parameter_layout,
    positional_variadic_tail,
    require_collected_variadic_formal,
)


def test_only_variadic_and_keyword_only_formals_are_not_fixed_positional():
    graph = SimpleNamespace(graph={
        "function_parameters": ("values", "level"),
        "positional_parameters": (),
        "keyword_only_parameters": ("level",),
        "variadic_positional_parameter": "values",
    })
    receiver, positional, all_parameters = _method_parameter_layout(graph)
    assert (receiver, positional, all_parameters) == (None, (), ("values", "level"))
    assert _variadic_parameter_layout(graph) == ("values", None)
    assert _callsite_parameter_name("arg:0", receiver, positional) is None
    assert _callsite_parameter_name("kw:level", receiver, positional) == "level"


def test_older_parameter_layout_retains_implicit_positional_parameters():
    graph = SimpleNamespace(graph={"function_parameters": ("value",)})
    assert _method_parameter_layout(graph) == (None, ("value",), ("value",))


@pytest.mark.parametrize(("definition", "expression", "expected"), [
    ("*values", "f()", ()),
    ("*values", "f(x)", ((31, "arg:0"),)),
    ("*values", "f(x, y, x)", ((31, "arg:0"), (18, "arg:1"), (31, "arg:2"))),
    ("x, *values, mode=0", "f(x, y, x, mode=1)", ((18, "arg:1"), (31, "arg:2"))),
    ("x, /, y, *values", "f(x, y=x)", ()),
])
def test_source_ordered_positional_collection(definition, expression, expected):
    signature = ast.parse(f"def f({definition}): pass").body[0].args
    call = ast.parse(expression, mode="eval").body
    # Physical iteration order can differ. The authored call slots select each occurrence.
    by_name = {"x": 31, "y": 18}
    inputs = tuple(reversed([(by_name[arg.id], f"arg:{i}") for i, arg in enumerate(call.args)]))
    assert positional_variadic_tail(call, signature, inputs) == expected


@pytest.mark.parametrize("expression", [
    "f(x, y, x=2)", "f(x, values=3)", "f(x, unknown=2)", "f(x, **kwargs)", "f(x, *runtime)",
])
def test_positional_tail_refuses_unproved_or_conflicting_call_shapes(expression):
    signature = ast.parse("def f(x, *values, mode=0): pass").body[0].args
    with pytest.raises(ValueError):
        positional_variadic_tail(ast.parse(expression, mode="eval").body, signature, ())


def test_leaked_scalar_tail_can_never_become_an_empty_specialization():
    source = {"variadic_positional_parameter": "rest"}
    with pytest.raises(ValueError, match="no proved tuple"):
        require_collected_variadic_formal(source, ("fixed",), ((81, "arg:0"), (27, "arg:1")))
    require_collected_variadic_formal(source, ("fixed",), ((81, "arg:0"), (73, "variadic:rest")))
    require_collected_variadic_formal(source, ("fixed",), ((81, "arg:0"),))
    with pytest.raises(ValueError, match="conflicting"):
        require_collected_variadic_formal(source, (), ((81, "variadic:rest"), (73, "variadic:rest")))


def test_variadic_physical_value_is_an_immutable_span_of_its_annotated_elements():
    from src.compiler.authored_parameter_abi import (
        _authored_parameter_value_annotations, _current_authored_parameter_annotations,
    )
    from src.compiler.fortran_c_shell import _authored_annotation_field_receipt
    graph = SimpleNamespace(graph={"function_parameter_annotations": {"count": "int", "values": "int"},
                                   "variadic_positional_parameter": "values"})
    values = _authored_parameter_value_annotations(graph)
    assert values == {"count": "int", "values": "tuple[int, ...]"}
    receipt = _authored_annotation_field_receipt(ast.parse(values["values"], mode="eval").body)
    assert (receipt["storage"], receipt["dtype"], receipt["rank"], receipt["mutable"]) == ("span", "int64", 1, False)
    assert _current_authored_parameter_annotations(graph)["values"] == "int"


def test_retained_signature_with_only_variadic_name_is_not_fixed_positional():
    graph = SimpleNamespace(graph={"function_parameters": ("values",),
                                   "variadic_positional_parameter": "values"})
    assert _method_parameter_layout(graph) == (None, (), ("values",))


def test_named_tail_cannot_drop_a_missing_lexical_operand():
    signature = ast.parse("def f(*values): pass").body[0].args
    with pytest.raises(ValueError, match="unresolved positional argument"):
        positional_variadic_tail(ast.parse("f(x,y)", mode="eval").body, signature, ((8,"arg:0"),))
