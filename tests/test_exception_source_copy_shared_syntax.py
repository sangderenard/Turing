"""Exception ingestion's source copy keeps parse's shared syntax shared.

``ast.parse`` gives every Name one shared ``Load()`` and every ``+`` one
shared ``Add()``.  ``_copy_source`` used to copy those and record a twin on
them, so each converted function lengthened one chain through the shared
object, and the bootstrap's 239th converted function overflowed deepcopy.
"""

from __future__ import annotations

import ast

from src.compiler.source_exception_ingestion import _SHARED_SYNTAX, _copy_source


def _module(count: int) -> ast.Module:
    return ast.parse("\n".join(
        f"def f{i}(a, b):\n    if a < b and not a:\n        a = a + b\n    return a"
        for i in range(count)
    ))


def test_shared_syntax_is_not_copied_and_gets_no_twin():
    tree = _module(2)
    first, second = tree.body
    copied = _copy_source(first)
    shared = {id(node): node for node in ast.walk(first) if isinstance(node, _SHARED_SYNTAX)}
    assert shared
    for node in ast.walk(copied):
        if isinstance(node, _SHARED_SYNTAX):
            assert id(node) in shared
    for node in shared.values():
        assert not hasattr(node, "_turing_source_copy")
    # Ordinary occurrences still record the node they became.
    assert first.body[0]._turing_source_copy is copied.body[0]
    assert ast.dump(copied) == ast.dump(first)


def test_many_copies_do_not_chain_through_shared_syntax():
    tree = _module(400)
    for function in tree.body:
        _copy_source(function)
    load = next(node.ctx for node in ast.walk(tree) if isinstance(node, ast.Name))
    assert not hasattr(load, "_turing_source_copy")
