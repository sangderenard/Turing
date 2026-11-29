"""An explicitly empty positional layout is an authored call contract."""

from types import SimpleNamespace

from src.compiler.call_argument_binding import (
    _callsite_parameter_name,
    _method_parameter_layout,
    _variadic_parameter_layout,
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
