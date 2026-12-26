"""Two cut-down views of one class declare one field.

``partition_authored_source`` keeps a class's own statements, ``__init__`` and
the selected method.  A dataclass declares its other fields in
``__post_init__``, which is a method like any other, so the unit of ``assess``
sees ``conditions`` only through its own unannotated assignment, and the unit
of ``__post_init__`` only through the annotated one.  Neither view's
statements contain the other's, and the row refuses the second view.

The program this is taken from is ``EngineCycleSim._node_conditions``
(engine_toy/engine_cycle_sim.py), compiled for the dyno cell on 2026-12-25.
Its recorded view was the complete authored class, whose cells are
``__post_init__`` and ``reset``.  Its refused view cited the one statement
that destructuring normalisation makes of
``self._node_conditions, self._effects = node_effects.assess(self)``: the
complete class was read before that normalisation, and a tuple target
declares no field there.

Nothing here compiles: the views are posted as the source compiler posts them.
"""

from __future__ import annotations

import ast

import pytest

from src.compiler import identity_concordance as concordance
from src.compiler.assignment_normalization import (
    normalize_destructuring_assignments,
)
from src.compiler.concordance_declarations import CLASS_FIELD_DECLARATION
from src.compiler.fortran_c_shell import _authored_dataclass_record_views
from src.compiler.project_compilation_product import partition_authored_source


SOURCE = '''
from dataclasses import dataclass

@dataclass
class Rec:
    size: int

    def __post_init__(self) -> None:
        self.conditions: dict = {}
        self.effect = 0

    def assess(self, n: int) -> int:
        self.conditions, self.effect = ({n: n}, n)
        return n

    def reset(self) -> int:
        self.conditions = {}
        return 0
'''

ROW = ("probe_two_views_module", "Rec", "conditions")

UNREPAIRED = pytest.mark.xfail(
    strict=True, raises=ValueError,
    reason="_class_schema_from_ast accepts a view without the annotation only "
           "when its statements are among the recorded view's",
)


def _authored(source):
    """The class as written: a declared source file is posted like this."""

    _authored_dataclass_record_views(
        ast.parse(source), source_module=ROW[0],
    )


def _unit(method, source=SOURCE):
    """The class as the unit of one method posts it."""

    partition, _retained = partition_authored_source(source, f"Rec.{method}")
    tree = ast.parse(partition)
    normalize_destructuring_assignments(tree)
    _authored_dataclass_record_views(tree, source_module=ROW[0])


@pytest.fixture
def book():
    book, token = concordance.begin_identity_book()
    try:
        yield book
    finally:
        concordance.end_identity_book(token)


def _annotation(book):
    return book.page(CLASS_FIELD_DECLARATION).latest(ROW).annotation


def _declaring_methods(book):
    cell = book.latest_ref(CLASS_FIELD_DECLARATION, ROW)
    return {
        source.row[1].rsplit(".", 1)[-1]
        for source, _stage in book.edges_into(cell)
    }


def test_the_declaring_view_cites_only_its_own_statement(book):
    _unit("__post_init__")
    assert _annotation(book) == "dict"
    assert _declaring_methods(book) == {"__post_init__"}


def test_a_method_alone_cites_only_its_own_statement(book):
    _unit("assess")
    assert _annotation(book) == ""
    assert _declaring_methods(book) == {"assess"}


def test_the_authored_class_does_not_cite_the_tuple_assignment(book):
    _authored(SOURCE)
    assert _annotation(book) == "dict"
    assert _declaring_methods(book) == {"__post_init__", "reset"}


def test_a_view_whose_statement_the_class_cited_reads_the_annotation(book):
    _authored(SOURCE)
    _unit("reset")
    assert _annotation(book) == "dict"



def test_the_authored_class_then_a_split_tuple_assignment(book):
    """The dyno cell's own order."""

    _authored(SOURCE)
    _unit("assess")
    assert _annotation(book) == "dict"



@pytest.mark.parametrize("method", ("assess", "reset"))
def test_the_declaring_view_then_another_methods_view(book, method):
    _unit("__post_init__")
    _unit(method)
    assert _annotation(book) == "dict"



@pytest.mark.parametrize("method", ("assess", "reset"))
def test_another_methods_view_then_the_declaring_view(book, method):
    _unit(method)
    _unit("__post_init__")
    assert _annotation(book) == "dict"


def test_two_annotations_in_two_cut_down_views_still_disagree(book):
    source = SOURCE.replace(
        "        self.conditions = {}\n", "        self.conditions: list = []\n",
    )
    assert source != SOURCE
    _unit("__post_init__", source)
    with pytest.raises(ValueError, match="class_field_declaration disagreement"):
        _unit("reset", source)



def test_one_statement_split_under_two_temporary_names(book):
    """The recorded view cites this very statement, at an earlier revision.

    Destructuring normalisation numbers its temporaries from zero in every
    tree.  With another tuple assignment before it, ``assess``'s statement
    reads ``..._1[0]`` in the complete class and ``..._0[0]`` in its own unit,
    so its span is revised and its cell is not the cell the row was derived
    from, though its place in the source is.
    """

    source = SOURCE.replace(
        "    def assess(",
        "    def warm(self) -> int:\n"
        "        first, second = (1, 2)\n"
        "        return first + second\n\n"
        "    def assess(",
    )
    complete = ast.parse(source)
    normalize_destructuring_assignments(complete)
    _authored_dataclass_record_views(complete, source_module=ROW[0])
    assert _declaring_methods(book) == {"__post_init__", "assess", "reset"}
    _unit("assess", source)
    assert _annotation(book) == "dict"


def test_a_class_of_this_name_at_another_place_still_disagrees(book):
    _authored(SOURCE)
    with pytest.raises(ValueError, match="class_field_declaration disagreement"):
        _unit("assess", "\n\n\n" + SOURCE)
