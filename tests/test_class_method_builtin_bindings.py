"""A discovered class's methods resolve their global names through builtins.

Program: YoungMan's map cache, ``with open(file_path, 'wb') as f:
pickle.dump(...)`` inside a method of an imported class.  The class bindings
held module globals only, so ``open`` resolved to nothing, the call carried no
extraction receipt, and the pickle scope kept its ``With``.
"""

import builtins
import pickle

from src.transmogrifier.graph.graph_express2 import _ast_definition_bindings

_shadowed = "module value"


class _MapCache:
    def save(self, path, values):
        with open(path, "wb") as stream:
            pickle.dump(values, stream)

    def count(self, values):
        return len([item for item in values if isinstance(item, int)])

    @staticmethod
    def label():
        return _shadowed


def test_a_class_method_builtin_is_bound_to_the_builtin():
    bindings = _ast_definition_bindings(_MapCache)
    assert bindings["open"] is builtins.open
    assert bindings["len"] is builtins.len
    # Names used only inside a nested comprehension are bound too.
    assert bindings["isinstance"] is builtins.isinstance
    assert bindings["pickle"] is pickle


def test_module_globals_keep_precedence_and_unused_builtins_stay_out():
    bindings = _ast_definition_bindings(_MapCache)
    assert bindings["_shadowed"] == "module value"
    assert "print" not in bindings and "max" not in bindings
