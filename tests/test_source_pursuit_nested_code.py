from __future__ import annotations

import ast

from src.compiler.concordance_declarations import SOURCE_FIELD_IDENTITY, SOURCE_METHOD_RETURN_FIELD_IDENTITY
from src.compiler.identity_concordance import current_identity_book
from src.transmogrifier.graph.graph_express2 import (
    _ast_definition_bindings,
    _expand_unresolved_ast_parents,
    _resolve_ast_value_reference,
)


def _nested_code_helper(value):
    return value * 2


def _comprehension_owner(values):
    return [_nested_code_helper(value) for value in values]


def test_comprehension_global_helper_is_an_exact_source_dependency():
    bindings = _ast_definition_bindings(_comprehension_owner)

    assert bindings["_nested_code_helper"] is _nested_code_helper

    tree, links, unresolved, _root_bindings = (
        _expand_unresolved_ast_parents(
            ast.parse(
                "def entry(values):\n"
                "    return _comprehension_owner(values)\n"
            ),
            {"_comprehension_owner": _comprehension_owner},
            include=lambda _value: True,
            pursuit_roots=("entry",),
            activation_roots=("entry",),
        )
    )

    definitions = {
        statement.name
        for statement in tree.body
        if isinstance(statement, ast.FunctionDef)
    }
    assert "_nested_code_helper" in definitions
    assert any(
        definition.name == "_nested_code_helper"
        and isinstance(call.func, ast.Name)
        and call.func.id == "_nested_code_helper"
        for definition, call in links
    )
    assert not any(
        item["name"] == "_nested_code_helper" for item in unresolved
    )


class _Reading:
    @classmethod
    def build(cls) -> "_Reading":
        return cls()


class _Cache:
    def reading(self):
        if not hasattr(self, "_reading"):
            self._reading = _Reading.build()
        return self._reading

    def maybe_reading(self, enabled):
        if not enabled:
            return None
        return self._reading


def test_source_of_unannotated_receiver_field_return_follows_the_factory_annotation():
    def resolve(source):
        return _resolve_ast_value_reference(ast.parse(source, mode="eval").body, {"cache": _Cache})

    assert resolve("cache.reading()") is _Reading
    assert resolve("cache.maybe_reading(False)") is None

    book = current_identity_book()
    method = book.page(SOURCE_METHOD_RETURN_FIELD_IDENTITY).latest((__name__, _Cache.reading.__qualname__))
    assert method == book.latest_ref(SOURCE_FIELD_IDENTITY, (f"{__name__}._Cache", "_reading"))
